import asyncio
import base64
import json
import os
import random
import re
import sys
import textwrap
import threading
import time
import urllib.error
import urllib.request
import uuid
import torch
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple, Union

from swift.infer_engine import RequestConfig, TransformersEngine
from swift.infer_engine.protocol import (
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    RolloutInferRequest,
    RolloutOutput,
    UsageInfo,
)
from swift.rewards import ORM, AsyncORM, orms, rm_plugins
from swift.rewards.rm_plugin import DefaultRMPlugin
# Register a context manager for gym training if needed.
# from swift.rollout.gym_env import ContextManager, Env, context_managers, envs
from swift.rollout.multi_turn import MultiTurnScheduler, multi_turns
from swift.template import Template
from swift.utils import get_logger, to_device

logger = get_logger()

_AUDIO_TOKEN_PATTERN = re.compile(r'<AUDIO_\d+>')
_AUDIO_TOKEN_ID_PATTERN = re.compile(r'<AUDIO_(\d+)>')

MUSECRITIC_USER_TEXT = '你是一位优秀的音乐评论家。\n\n你的任务是聆听一首歌曲，基于可听到的音乐现象，撰写一份专业、详尽的评论, 以简体中文返回。\n\n5个评价维度定义如下：\n1. Overall Coherence\n   This dimension evaluates the musical and emotional continuity across different sections of the song, including intro, verse, chorus, and outro. High scores reflect smooth transitions, consistent dynamics, and a unified emotional tone throughout the piece.\n2. Memorability\n   This refers to the presence of distinctive musical features, such as a catchy melody, rhythmic motif, or lyrical hook, that make the song easy to remember after a single listen. Highly memorable songs typically exhibit a strong, repeatable musical identity.\n3. Naturalness of Vocal Breathing and Phrasing\n   This dimension evaluates the phrasing quality and breath control in the vocal performance. It considers whether the phrasing aligns well with semantic breaks and rhythmic cues, and whether the breathing patterns support a fluent, natural delivery without disrupting the singing flow.\n4. Clarity of Song Structure\n   This dimension measures how clearly the song is structured into recognizable sections (e.g., verse, chorus, bridge), as well as the logic and coherence of the structural design. Both conventional structures and well-executed novel structures can achieve high scores, provided the segmentation is clear and musically meaningful.\n5. Overall Musicality\n   This is an overall evaluation of listening enjoyment, considering factors such as melody, harmony, instrumentation, and the integration between vocals and accompaniment. It reflects the general aesthetic satisfaction a listener derives from the song.\n\n**任务要求：**\n\n对于提供的歌曲音频，请按照以下要求进行评论：\n\n1. 使用专业的音乐理论和音频制作相关的专业术语\n2. 请从五个维度分别给出详细的分析（critical/评论），以“标号+维度”起始，如“1.Overall Coherence: ”\n3. 每个维度的分析必须包含基于歌曲的具体原因和音乐现象（例如：旋律重复/变化、段落能量起伏、节奏密度变化、和声走向、人声换气位置、伴奏编配变化等）\n4. 你需要基于可听到的音乐现象，给出专业、具体、可解释的评论\n5. 仅关注音乐歌曲本身，不要编造歌曲主唱名字或乐队名称，只提供歌曲音频 \n\n现在，请开始评估歌曲。\n<audio>\n'
MUSECRITIC_SCORE_KEYS = ['Coherence', 'Musicality', 'Memorability', 'Clarity', 'Naturalness']


def _extract_audio_tokens(text: str) -> str:
    """Extract and concatenate all ``<AUDIO_*>`` tokens from one text span."""
    if not text:
        return ''
    return ''.join(_AUDIO_TOKEN_PATTERN.findall(text))


def _extract_audio_token_ids(text: str) -> List[int]:
    if not text:
        return []
    return [int(x) for x in _AUDIO_TOKEN_ID_PATTERN.findall(text)]


def _extract_audio_tokens_from_messages(messages: Optional[List[Dict]]) -> str:
    """Extract assistant audio tokens from all turns in conversation order."""
    if not messages:
        return ''
    return ''.join(
        _extract_audio_tokens(msg.get('content') or '')
        for msg in messages
        if msg.get('role') == 'assistant')


def _count_audio_tokens(text: str) -> int:
    return len(_AUDIO_TOKEN_PATTERN.findall(text or ''))

_RESULT_JSONL_LOCK = threading.Lock()
_DEFAULT_RESULT_PATH = '/path/to/MuseCritic/muse_grpo/result.jsonl'


def _get_result_jsonl_path() -> str:
    return os.getenv('MUSE_ROLLOUT_RESULT_PATH', _DEFAULT_RESULT_PATH)


def _append_result_jsonl(record: Dict[str, Any]) -> None:
    path = _get_result_jsonl_path()
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with _RESULT_JSONL_LOCK:
        with open(path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')


def _full_completion_text(messages: Optional[List[Dict]]) -> str:
    if not messages:
        return ''
    return ''.join(msg.get('content', '') or '' for msg in messages if msg.get('role') == 'assistant')


def _select_final_trajectory_item(trajectory: List[Dict]) -> Dict[str, Any]:
    """Select the trajectory item with the most generated assistant content."""
    if not trajectory:
        return {}

    def _score(item: Dict[str, Any]) -> Tuple[int, int, int]:
        messages = item.get('messages') or []
        rollout_infos = item.get('rollout_infos') or {}
        return (
            int(rollout_infos.get('num_turns') or 0),
            len(messages),
            len(_extract_audio_tokens_from_messages(messages)),
        )

    return max(trajectory, key=_score)


def _safe_name(value: str) -> str:
    return re.sub(r'[^0-9A-Za-z_.-]+', '_', value or '')


def _get_process_rank() -> int:
    for key in ('RANK', 'LOCAL_RANK', 'PROCESS_INDEX', 'LOCAL_PROCESS_INDEX'):
        value = os.getenv(key)
        if value is None or value == '':
            continue
        try:
            return int(value)
        except ValueError:
            continue
    return 0


def _post_json(url: str, payload: Dict[str, Any], timeout: int,
               headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    request_headers = {'Content-Type': 'application/json'}
    if headers:
        request_headers.update(headers)
    request = urllib.request.Request(url, data=data, headers=request_headers, method='POST')
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode('utf-8')
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')
        raise RuntimeError(f'POST {url} failed: HTTP {exc.code}: {detail}') from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f'POST {url} failed: {exc}') from exc
    return json.loads(body)


def _split_urls(value: str) -> List[str]:
    return [item.strip().rstrip('/') for item in (value or '').split(',') if item.strip()]


def _parse_musecritic_response(content: str) -> Dict[str, Any]:
    try:
        data = json.loads(content)
        if isinstance(data, dict) and 'reward_scores' in data:
            scores = {
                key: float(data['reward_scores'][key])
                for key in MUSECRITIC_SCORE_KEYS
            }
            return {
                'infer_critic': data.get('infer_critic', ''),
                'reward_scores': scores,
            }
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        pass
    return {'infer_critic': content, 'reward_scores': {}}


def _musecritic_prompt_with_single_audio(text: str) -> str:
    text = text or ''
    if '<audio>' in text:
        return text
    return f'{text}<audio>'


def _save_grouped_rollout_results(records: List[Tuple[str, str, Dict[str, Any]]]) -> None:
    """Group rollouts by prompt ID and write ``completion_{idx}`` fields."""
    grouped: Dict[str, List[Tuple[str, str, Dict[str, Any]]]] = defaultdict(list)
    for prompt_id, request_id, payload in records:
        grouped[prompt_id].append((request_id, payload['completion'], payload))

    for prompt_id, items in grouped.items():
        record: Dict[str, Any] = {'prompt_id': prompt_id}
        for idx, (request_id, completion, payload) in enumerate(items):
            record[f'completion_{idx}'] = completion
            record[f'completion_{idx}_audio_tokens'] = _count_audio_tokens(completion)
            record[f'completion_{idx}_chars'] = len(completion)
            record[f'completion_{idx}_tokens'] = payload.get('total_completion_tokens', 0)
            record[f'completion_{idx}_request_id'] = request_id
            record[f'turn_token_counts_{idx}'] = payload.get('turn_token_counts', [])
            record[f'turn_char_counts_{idx}'] = payload.get('turn_char_counts', [])
            record[f'turn_finish_reasons_{idx}'] = payload.get('turn_finish_reasons', [])
            record[f'num_turns_{idx}'] = payload.get('num_turns', 0)
            record[f'reward_{idx}'] = payload.get('reward')
            record[f'reward_scores_{idx}'] = payload.get('reward_scores', {})
            record[f'audio_path_{idx}'] = payload.get('audio_path', '')
            record[f'truncated_over_length_{idx}'] = payload.get('truncated_over_length', False)
        _append_result_jsonl(record)

"""
TO CUSTOMIZE REWARD FUNCTION:
    Step 1: Define a Reward Class
        Implement your custom reward calculation logic within the __call__ method.
        The method accepts the model's output completions and dataset columns (passed as kwargs) as input parameters.

    Step 2: Add your reward function to the orms registry:
        orms['my_reward_function'] = MyRewardFunction

    Step 3: Configure the Arguments
        Run the script with:
        --external_plugins /path/to/plugin.py \
        --reward_funcs my_reward_function
"""

class MusecriticRM(ORM):
    """MuseCritic reward: audio tokens -> MuCodec waveform -> mean of five scores.

    For multi-turn rollouts, complete trajectories are processed in request ID
    order so that ``completion_i``, ``audio_i``, and ``reward_i`` remain aligned.

    Optional environment variables:
        MUSE_MUCODEC_API_BASES: Comma-separated MuCodec service URLs; takes
            precedence over MUSE_MUCODEC_API_BASE.
        MUSE_MUCODEC_API_BASE: MuCodec service URL. Defaults to
            http://127.0.0.1:8003.
        MUSE_CRITIC_API_BASES: Comma-separated OpenAI-compatible MuseCritic
            service URLs; takes precedence over MUSE_CRITIC_API_BASE.
        MUSE_CRITIC_API_BASE: OpenAI-compatible MuseCritic service URL.
            Defaults to http://127.0.0.1:8002/v1.
        MUSECRITIC_RM_AUDIO_DIR: Directory for decoded waveform files.
        MUSECRITIC_RM_STRICT: Whether service failures raise exceptions.
            Defaults to true.
        MUSECRITIC_RM_FAIL_REWARD: Reward assigned to failed samples when
            strict mode is disabled. Defaults to 0.0.
    """

    def __init__(self, args=None, **kwargs):
        super().__init__(args, **kwargs)
        self.mucodec_api_bases = _split_urls(os.getenv('MUSE_MUCODEC_API_BASES', ''))
        if not self.mucodec_api_bases:
            self.mucodec_api_bases = _split_urls(os.getenv('MUSE_MUCODEC_API_BASE', 'http://127.0.0.1:8003'))
        self.mucodec_api_bases = [
            base[:-3].rstrip('/') if base.endswith('/v1') else base
            for base in self.mucodec_api_bases
        ]
        self.musecritic_api_bases = _split_urls(os.getenv('MUSE_CRITIC_API_BASES', ''))
        if not self.musecritic_api_bases:
            self.musecritic_api_bases = _split_urls(os.getenv('MUSE_CRITIC_API_BASE', 'http://127.0.0.1:8002/v1'))
        self.musecritic_api_key = os.getenv('MUSE_CRITIC_API_KEY', 'EMPTY')
        self.musecritic_served_model = os.getenv('MUSE_CRITIC_SERVED_MODEL', 'MuseCritic')
        self.musecritic_max_tokens = int(os.getenv('MUSE_CRITIC_MAX_NEW_TOKENS', '4096'))
        self.max_mucodec_workers = int(os.getenv('MUSE_MUCODEC_MAX_WORKERS', str(len(self.mucodec_api_bases) or 1)))
        self.max_musecritic_workers = int(os.getenv('MUSE_CRITIC_MAX_WORKERS', '8'))
        self.user_text = os.getenv('MUSECRITIC_RM_USER_TEXT', MUSECRITIC_USER_TEXT)
        self.audio_dir = os.getenv(
            'MUSECRITIC_RM_AUDIO_DIR',
            '/path/to/MuseCritic/muse_grpo/decoded_audio')
        self.timeout = int(os.getenv('MUSECRITIC_RM_TIMEOUT', '900'))
        self.strict = os.getenv('MUSECRITIC_RM_STRICT', 'true').lower() not in {'0', 'false', 'no'}
        self.fail_reward = float(os.getenv('MUSECRITIC_RM_FAIL_REWARD', '0.0'))
        self.dispatch_rank = _get_process_rank()
        os.makedirs(self.audio_dir, exist_ok=True)
        logger.info(
            f'MusecriticRM dispatch_rank={self.dispatch_rank}, '
            f'mucodec_services={len(self.mucodec_api_bases)}, '
            f'musecritic_services={len(self.musecritic_api_bases)}')

    @staticmethod
    def _full_completion_text(messages: Optional[List[Dict]]) -> str:
        return _full_completion_text(messages)

    def _balanced_service_index(self, index: int, local_batch_size: int, num_services: int) -> int:
        if num_services <= 0:
            raise RuntimeError('No service URL is configured')
        local_batch_size = max(1, int(local_batch_size))
        return (self.dispatch_rank * local_batch_size + index) % num_services

    def _mucodec_service_index_for_item(self, index: int, local_batch_size: int) -> int:
        if not self.mucodec_api_bases:
            raise RuntimeError('No MuCodec service URL is configured')
        return self._balanced_service_index(index, local_batch_size, len(self.mucodec_api_bases))

    def _mucodec_api_base_for_item(self, index: int, local_batch_size: int) -> str:
        return self.mucodec_api_bases[self._mucodec_service_index_for_item(index, local_batch_size)]

    def _musecritic_service_index_for_item(self, index: int, local_batch_size: int) -> int:
        if not self.musecritic_api_bases:
            raise RuntimeError('No MuseCritic service URL is configured')
        return self._balanced_service_index(index, local_batch_size, len(self.musecritic_api_bases))

    def _musecritic_api_base_for_item(self, index: int, local_batch_size: int) -> str:
        return self.musecritic_api_bases[self._musecritic_service_index_for_item(index, local_batch_size)]

    def _decode_completion_to_wav(
            self, completion: str, request_id: str, index: int, local_batch_size: int = 1) -> str:
        token_ids = _extract_audio_token_ids(completion)
        if not token_ids:
            raise ValueError(f'{request_id}: no <AUDIO_*> token found in completion')

        url = f'{self._mucodec_api_base_for_item(index, local_batch_size)}/v1/audio/decode'
        response = _post_json(url, {'tokens': token_ids}, timeout=self.timeout)
        audio_base64 = response.get('audio_base64')
        if not audio_base64:
            raise RuntimeError(f'{request_id}: MuCodec response is missing audio_base64')

        file_name = f'{int(time.time() * 1000)}_{index:04d}_{_safe_name(request_id) or uuid.uuid4().hex}.wav'
        audio_path = os.path.join(self.audio_dir, file_name)
        with open(audio_path, 'wb') as f:
            f.write(base64.b64decode(audio_base64))
        return audio_path

    def _decode_completions_to_wavs(self, items: List[Tuple[str, str]]) -> List[Dict[str, Any]]:
        """Call MuCodec services concurrently while preserving item order."""
        results: List[Optional[Dict[str, Any]]] = [None] * len(items)
        if not items:
            return []

        local_batch_size = len(items)
        dispatch_counts = Counter(
            self._mucodec_service_index_for_item(index, local_batch_size)
            for index in range(local_batch_size)
        )
        logger.info(
            f'MusecriticRM MuCodec balanced dispatch: rank={self.dispatch_rank}, '
            f'items={local_batch_size}, service_counts={dict(sorted(dispatch_counts.items()))}')
        max_workers = max(1, min(len(items), self.max_mucodec_workers, len(self.mucodec_api_bases)))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_index = {
                executor.submit(
                    self._decode_completion_to_wav, completion, request_id, index, local_batch_size): index
                for index, (request_id, completion) in enumerate(items)
            }
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                request_id, _ = items[index]
                try:
                    results[index] = {'audio_path': future.result(), 'error': None}
                except Exception as exc:
                    results[index] = {'audio_path': '', 'error': exc}
                    if self.strict:
                        raise exc
                    logger.warning(
                        f'MusecriticRM request={request_id} MuCodec decode failed, '
                        f'use fail_reward={self.fail_reward}: {exc}')
        return [result or {'audio_path': '', 'error': RuntimeError('MuCodec decode missing result')} for result in results]

    def _score_audio(
            self, audio_path: str, request_id: str = '', index: int = 0,
            local_batch_size: int = 1) -> Tuple[float, Dict[str, Any]]:
        url = f'{self._musecritic_api_base_for_item(index, local_batch_size)}/chat/completions'
        headers = {}
        if self.musecritic_api_key:
            headers['Authorization'] = f'Bearer {self.musecritic_api_key}'
        payload = {
            'model': self.musecritic_served_model,
            'messages': [{
                'role': 'user',
                'content': _musecritic_prompt_with_single_audio(self.user_text),
            }],
            'audios': [audio_path],
            'max_tokens': self.musecritic_max_tokens,
            'temperature': 0,
        }
        response = _post_json(url, payload, timeout=self.timeout, headers=headers)
        if response.get('object') == 'error':
            raise RuntimeError(response.get('message', 'unknown MuseCritic deploy error'))
        content = response['choices'][0]['message']['content']
        parsed = _parse_musecritic_response(content)
        scores = parsed.get('reward_scores') or {}
        if not scores:
            raise RuntimeError(
                'MuseCritic returned no reward_scores. Check the service log from '
                'muse_grpo/deploy/musecritic/deploy.sh.')
        reward = sum(float(scores[key]) for key in MUSECRITIC_SCORE_KEYS) / len(MUSECRITIC_SCORE_KEYS)
        return reward, parsed

    def _score_audios(self, audio_paths: List[str], request_ids: List[str]) -> List[Dict[str, Any]]:
        """Submit MuseCritic requests concurrently; the server may batch them."""
        results: List[Optional[Dict[str, Any]]] = [None] * len(audio_paths)
        if not audio_paths:
            return []

        local_batch_size = len(audio_paths)
        dispatch_counts = Counter(
            self._musecritic_service_index_for_item(index, local_batch_size)
            for index in range(local_batch_size)
        )
        logger.info(
            f'MusecriticRM MuseCritic balanced dispatch: rank={self.dispatch_rank}, '
            f'items={local_batch_size}, service_counts={dict(sorted(dispatch_counts.items()))}')
        max_workers = max(1, min(len(audio_paths), self.max_musecritic_workers))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_index = {
                executor.submit(
                    self._score_audio, audio_path, request_ids[index], index, local_batch_size): index
                for index, audio_path in enumerate(audio_paths)
            }
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                request_id = request_ids[index]
                try:
                    reward, parsed = future.result()
                    results[index] = {
                        'reward': reward,
                        'reward_scores': parsed.get('reward_scores', {}),
                        'infer_critic': parsed.get('infer_critic', ''),
                        'error': None,
                    }
                except Exception as exc:
                    if self.strict:
                        raise exc
                    logger.warning(
                        f'MusecriticRM request={request_id} MuseCritic score failed, '
                        f'use fail_reward={self.fail_reward}: {exc}')
                    results[index] = {
                        'reward': self.fail_reward,
                        'reward_scores': {},
                        'infer_critic': '',
                        'error': exc,
                    }
        return [
            result or {
                'reward': self.fail_reward,
                'reward_scores': {},
                'infer_critic': '',
                'error': RuntimeError('MuseCritic score missing result'),
            }
            for result in results
        ]

    def _reward_one(self, completion: str, request_id: str, index: int) -> Tuple[float, Dict[str, Any]]:
        audio_path = self._decode_completion_to_wav(completion, request_id, index)
        reward, parsed = self._score_audio(audio_path)
        return reward, {
            'audio_path': audio_path,
            'reward_scores': parsed.get('reward_scores', {}),
            'infer_critic': parsed.get('infer_critic', ''),
        }

    def _handle_failure(self, exc: Exception, request_id: str) -> float:
        if self.strict:
            raise exc
        logger.warning(f'MusecriticRM request={request_id} failed, use fail_reward={self.fail_reward}: {exc}')
        return self.fail_reward

    def __call__(self, completions, **kwargs) -> List[float]:
        trajectory_inputs: Optional[Dict[str, List[Dict]]] = kwargs.get('trajectory_inputs')
        request_ids = kwargs.get('request_id')
        if trajectory_inputs and request_ids:
            reward_by_request_id: Dict[str, float] = {}
            save_records: List[Tuple[str, str, Dict[str, Any]]] = []
            unique_request_ids = list(dict.fromkeys(request_ids))
            logger.info(
                f'MusecriticRM received {len(request_ids)} reward rows, '
                f'decode/score {len(unique_request_ids)} unique completions.')
            prepared_items: List[Dict[str, Any]] = []
            for idx, request_id in enumerate(unique_request_ids):
                trajectory = trajectory_inputs[request_id]
                final_item = _select_final_trajectory_item(trajectory)
                final_messages = final_item.get('messages') or []
                full_text = self._full_completion_text(final_messages)
                audio_completion = _extract_audio_tokens_from_messages(final_messages)
                prompt_id = final_item.get('prompt_id') or trajectory[0].get('prompt_id', request_id)
                rollout_infos = final_item.get('rollout_infos') or {}
                prepared_items.append({
                    'index': idx,
                    'request_id': request_id,
                    'prompt_id': prompt_id,
                    'completion': audio_completion,
                    'full_text_len': len(full_text),
                    'rollout_infos': rollout_infos,
                })

            decode_results = self._decode_completions_to_wavs([
                (item['request_id'], item['completion']) for item in prepared_items
            ])
            scoreable_indices = [
                index for index, result in enumerate(decode_results)
                if result.get('audio_path') and result.get('error') is None
            ]
            score_results_by_index: Dict[int, Dict[str, Any]] = {}
            if scoreable_indices:
                score_results = self._score_audios(
                    [decode_results[index]['audio_path'] for index in scoreable_indices],
                    [prepared_items[index]['request_id'] for index in scoreable_indices],
                )
                score_results_by_index = dict(zip(scoreable_indices, score_results))

            for idx, item in enumerate(prepared_items):
                request_id = item['request_id']
                decode_result = decode_results[idx]
                score_result = score_results_by_index.get(idx)
                if decode_result.get('error') is not None:
                    reward = self._handle_failure(decode_result['error'], request_id)
                    reward_meta = {}
                elif score_result is None:
                    reward = self._handle_failure(
                        RuntimeError('MuseCritic returned no score result'), request_id
                    )
                    reward_meta = {}
                else:
                    reward = float(score_result['reward'])
                    reward_meta = {
                        'audio_path': decode_result.get('audio_path', ''),
                        'reward_scores': score_result.get('reward_scores', {}),
                        'infer_critic': score_result.get('infer_critic', ''),
                    }
                reward_by_request_id[request_id] = reward

                rollout_infos = item['rollout_infos']
                save_records.append((item['prompt_id'], request_id, {
                    'completion': item['completion'],
                    'total_completion_tokens': rollout_infos.get('total_completion_tokens'),
                    'turn_token_counts': rollout_infos.get('turn_token_counts', []),
                    'turn_char_counts': rollout_infos.get('turn_char_counts', []),
                    'turn_finish_reasons': rollout_infos.get('turn_finish_reasons', []),
                    'num_turns': rollout_infos.get('num_turns'),
                    'reward': reward,
                    'reward_scores': reward_meta.get('reward_scores', {}),
                    'audio_path': reward_meta.get('audio_path', ''),
                    'truncated_over_length': rollout_infos.get('truncated_over_length', False),
                }))
                logger.info(
                    f'MusecriticRM trajectory={request_id}, chars={item["full_text_len"]}, '
                    f'audio_tokens={_count_audio_tokens(item["completion"])}, '
                    f'tokens={rollout_infos.get("total_completion_tokens", "n/a")}, '
                    f'turn_tokens={rollout_infos.get("turn_token_counts", [])}, '
                    f'reward={reward:.4f}, audio={reward_meta.get("audio_path", "")}')
            if save_records:
                _save_grouped_rollout_results(save_records)
            return [reward_by_request_id[request_id] for request_id in request_ids]

        messages_list = kwargs.get('messages')
        rewards = []
        for idx, completion in enumerate(completions):
            if messages_list and idx < len(messages_list):
                text = _extract_audio_tokens_from_messages(messages_list[idx])
            else:
                text = _extract_audio_tokens(completion or '')
            request_id = f'completion_{idx}'
            try:
                reward, reward_meta = self._reward_one(text, request_id, idx)
            except Exception as exc:
                reward = self._handle_failure(exc, request_id)
                reward_meta = {}
            rewards.append(reward)
            logger.info(
                f'MusecriticRM request={request_id}, audio_tokens={_count_audio_tokens(text)}, '
                f'reward={reward:.4f}, audio={reward_meta.get("audio_path", "")}')
        return rewards


orms['musecritic_rm'] = MusecriticRM


"""
TO CUSTOMIZE MULTITURN SCHEDULER:
    Step 1: Define a Scheduler Class
        Implement your custom scheduler with the following methods:
            - step (Required): Constructs the next round of the infer request.
            - check_finished (Optional): Determines whether the current round has finished,
                which defaults to ending when the inference result is truncated (over length) or
                when the maximum number of rounds is reached.
            or override run method in MultiTurnScheduler class.

        Both methods accept:
            - the last turn's InferRequest/response_choice
            - the current turn count

    Step 2: Add your scheduler to the multi_turns registry:
        multi_turns['my_scheduler'] = MyScheduler

    Step 3: Configure the Arguments
        Run the script with:
        swift rollout \
            --external_plugins /path/to/plugin.py \
            --multi_turn_scheduler muse_multi_turn_scheduler \
            --vllm_use_async_engine true

        swift rlhf \
            --rlhf_type grpo \
            --external_plugins /path/to/plugin.py \
            --reward_funcs musecritic_rm \
            --use_vllm true \
            --vllm_mode server \
            --vllm_server_pass_dataset true \
            --vllm_use_async_engine true \
            --async_generate false
"""


class MuseMultiTurnScheduler(MultiTurnScheduler):
    """Multi-turn rollout scheduler for multi-segment music generation.

    Dataset format (alternating user/assistant or prompt*/assistant turns)::

        {"messages": [
            {"role": "user", "content": "prompt1"},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "prompt2"},
            {"role": "assistant", "content": ""},
            ...
        ]}

    Rollout procedure (append one turn at a time instead of concatenating the
    complete history before generation):
        1. Keep prompt1 -> generate response1
        2. prompt1 + response1 + prompt2 -> generate response2
        3. prompt1 + response1 + prompt2 + response2 + prompt3 -> generate response3
        ...

    The number of turns is determined by the number of user/prompt* messages in
    the current sample. Each turn has an independent ``max_tokens=3000`` limit,
    matching ``GEN_KWARGS`` in ``batch_multi_generate.py``. Reaching the
    per-turn limit does not terminate the trajectory. When cumulative generation
    approaches ``MAX_TOTAL_TOKENS``, the scheduler truncates the current
    completion and stops subsequent turns to avoid passing a negative token
    budget to vLLM.
    """

    PROMPT_ROLES = {'user'}
    # Match GEN_KWARGS['max_tokens'] in Muse/infer/batch_multi_generate.py.
    MAX_TOKENS_PER_TURN = 3000
    # Both vLLM max_model_len and training max_length default to 20,000. Reserve
    # at least one turn of generation capacity before continuing.
    MAX_TOTAL_TOKENS = int(os.getenv('MUSE_GRPO_MAX_TOTAL_TOKENS', '20000'))
    LENGTH_CHECK_MARGIN = int(os.getenv('MUSE_GRPO_LENGTH_CHECK_MARGIN', '64'))

    def _is_prompt_role(self, role: str) -> bool:
        return role in self.PROMPT_ROLES or (isinstance(role, str) and role.startswith('prompt'))

    def _extract_prompt_turns(self, messages: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        """Extract the system prefix and user turns, ignoring assistant targets."""
        prefix: List[Dict] = []
        prompts: List[Dict] = []
        idx = 0
        while idx < len(messages):
            msg = messages[idx]
            role = msg['role']
            if role == 'system':
                prefix.append(deepcopy(msg))
                idx += 1
            elif self._is_prompt_role(role):
                prompt_msg = deepcopy(msg)
                prompt_msg['role'] = 'user'
                prompts.append(prompt_msg)
                idx += 1
                if idx < len(messages) and messages[idx]['role'] == 'assistant':
                    idx += 1
            elif role == 'assistant':
                idx += 1
            else:
                idx += 1
        return prefix, prompts

    def _should_stop_rollout(self, current_turn: int, total_turns: int,
                             response_choice: ChatCompletionResponseChoice) -> bool:
        """Continue the trajectory after a per-turn max-token truncation."""
        if current_turn >= total_turns:
            return True
        # Log truncation for diagnostics without ending on finish_reason='length'.
        if response_choice.finish_reason == 'length':
            logger.info(
                f'MuseMultiTurnScheduler turn {current_turn}/{total_turns} hit max_tokens, '
                'continue next prompt turn.')
        return False

    def _should_stop_for_length(self, total_completion_tokens: int, current_turn: int,
                                total_turns: int) -> bool:
        if current_turn >= total_turns:
            return False
        next_turn_budget = self.MAX_TOKENS_PER_TURN
        if total_completion_tokens >= self.MAX_TOTAL_TOKENS:
            return True
        return total_completion_tokens + next_turn_budget > self.MAX_TOTAL_TOKENS

    def _get_tokenizer(self):
        tokenizer = getattr(self, '_tokenizer', None)
        if tokenizer is not None:
            return tokenizer
        infer_engine = getattr(self, 'infer_engine', None)
        tokenizer = getattr(infer_engine, 'tokenizer', None)
        if tokenizer is not None:
            return tokenizer
        template = getattr(infer_engine, 'template', None)
        return getattr(template, 'tokenizer', None)

    def _estimate_prompt_tokens(self, messages: List[Dict]) -> Optional[int]:
        tokenizer = self._get_tokenizer()
        if tokenizer is None:
            return None
        try:
            if hasattr(tokenizer, 'apply_chat_template'):
                input_ids = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                )
                return len(input_ids)
        except Exception as exc:
            logger.warning(f'MuseMultiTurnScheduler failed to apply chat template for length check: {exc}')
        try:
            text = ''.join(str(msg.get('content', '') or '') for msg in messages)
            return len(tokenizer.encode(text, add_special_tokens=True))
        except Exception as exc:
            logger.warning(f'MuseMultiTurnScheduler failed to estimate prompt length: {exc}')
            return None

    def _empty_length_response(self, prompt_tokens: int = 0) -> ChatCompletionResponse:
        return ChatCompletionResponse(
            model='muse-rollout',
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(role='assistant', content=''),
                    finish_reason='length',
                    token_ids=[],
                )
            ],
            usage=UsageInfo(
                prompt_tokens=max(prompt_tokens, 0),
                completion_tokens=0,
                total_tokens=max(prompt_tokens, 0),
            ),
        )

    async def run(self, infer_request: RolloutInferRequest, request_config: RequestConfig,
                  **kwargs) -> RolloutOutput:
        prefix_msgs, user_prompts = self._extract_prompt_turns(infer_request.messages)
        if not user_prompts:
            raise ValueError(
                'MuseMultiTurnScheduler: no user/prompt* turn found in messages'
            )

        total_turns = len(user_prompts)
        current_request = deepcopy(infer_request)
        current_request.messages = prefix_msgs + [deepcopy(user_prompts[0])]

        current_turn = 1
        total_response_ids: List[List[int]] = []
        total_response_loss_mask: List[List[int]] = []
        total_rollout_logprobs: List[List[float]] = []
        turn_token_counts: List[int] = []
        turn_char_counts: List[int] = []
        turn_finish_reasons: List[str] = []
        truncated_over_length = False
        response: Optional[ChatCompletionResponse] = None

        while True:
            # Apply an independent per-turn max_tokens limit matching GEN_KWARGS
            # in batch_multi_generate.
            turn_request_config = deepcopy(request_config)
            prompt_tokens = self._estimate_prompt_tokens(current_request.messages)
            if prompt_tokens is not None:
                remaining_tokens = self.MAX_TOTAL_TOKENS - prompt_tokens - self.LENGTH_CHECK_MARGIN
                if remaining_tokens < 1:
                    truncated_over_length = True
                    logger.warning(
                        f'MuseMultiTurnScheduler stop before vLLM call: current_turn={current_turn}, '
                        f'total_turns={total_turns}, prompt_tokens={prompt_tokens}, '
                        f'max_total_tokens={self.MAX_TOTAL_TOKENS}, '
                        f'length_check_margin={self.LENGTH_CHECK_MARGIN}.')
                    response = response or self._empty_length_response(prompt_tokens)
                    break
                turn_request_config.max_tokens = min(self.MAX_TOKENS_PER_TURN, remaining_tokens)
            else:
                turn_request_config.max_tokens = self.MAX_TOKENS_PER_TURN

            response = await self.infer_engine.infer_async(
                current_request, turn_request_config, **kwargs)
            response_choice = response.choices[0]
            completion = (response_choice.message.content or '').strip()
            current_request.messages.append({'role': 'assistant', 'content': completion})

            token_ids = list(response_choice.token_ids) if response_choice.token_ids else []
            turn_token_counts.append(len(token_ids))
            turn_char_counts.append(len(completion))
            turn_finish_reasons.append(response_choice.finish_reason or 'unknown')
            if token_ids:
                total_response_ids.append(token_ids)
                total_response_loss_mask.append([1] * len(token_ids))
                logprobs = self._extract_logprobs_from_choice(response_choice)
                if logprobs:
                    total_rollout_logprobs.append(logprobs)

            logger.info(
                f'MuseMultiTurnScheduler turn {current_turn}/{total_turns}: '
                f'tokens={len(token_ids)}, chars={len(completion)}, '
                f'finish_reason={response_choice.finish_reason}, '
                f'requested_max_tokens={turn_request_config.max_tokens}, '
                f'prompt_tokens={prompt_tokens if prompt_tokens is not None else "unknown"}')

            should_stop = self._should_stop_rollout(current_turn, total_turns, response_choice)
            if should_stop:
                break

            total_completion_tokens_so_far = sum(turn_token_counts)
            if self._should_stop_for_length(total_completion_tokens_so_far, current_turn, total_turns):
                truncated_over_length = True
                logger.warning(
                    f'MuseMultiTurnScheduler stop before next turn: current_turn={current_turn}, '
                    f'total_turns={total_turns}, total_completion_tokens={total_completion_tokens_so_far}, '
                    f'max_total_tokens={self.MAX_TOTAL_TOKENS}, '
                    f'reserved_next_turn_tokens={self.MAX_TOKENS_PER_TURN}')
                break

            current_request.messages.append(deepcopy(user_prompts[current_turn]))
            current_turn += 1

        final_rollout_logprobs = total_rollout_logprobs
        if total_rollout_logprobs and total_response_loss_mask:
            total_logprob_count = sum(len(turn_lps) for turn_lps in total_rollout_logprobs)
            total_loss_mask_1_count = sum(sum(mask) for mask in total_response_loss_mask)
            if total_loss_mask_1_count != total_logprob_count:
                final_rollout_logprobs = []

        total_completion_tokens = sum(turn_token_counts)
        total_completion_chars = sum(turn_char_counts)

        rollout_infos = {
            'num_turns': current_turn,
            'total_prompt_turns': len(user_prompts),
            'turn_token_counts': turn_token_counts,
            'turn_char_counts': turn_char_counts,
            'turn_finish_reasons': turn_finish_reasons,
            'total_completion_tokens': total_completion_tokens,
            'total_completion_chars': total_completion_chars,
            'max_tokens_per_turn': self.MAX_TOKENS_PER_TURN,
            'max_total_tokens': self.MAX_TOTAL_TOKENS,
            'truncated_over_length': truncated_over_length,
        }

        logger.info(
            f'MuseMultiTurnScheduler finished {current_turn}/{len(user_prompts)} turns, '
            f'messages={len(current_request.messages)}, '
            f'total_tokens={total_completion_tokens}, total_chars={total_completion_chars}, '
            f'turn_tokens={turn_token_counts}')

        return RolloutOutput(
            response=response,
            messages=current_request.messages,
            response_token_ids=total_response_ids,
            response_loss_mask=total_response_loss_mask,
            rollout_infos=rollout_infos,
            rollout_logprobs=final_rollout_logprobs,
        )


multi_turns['muse_multi_turn_scheduler'] = MuseMultiTurnScheduler
