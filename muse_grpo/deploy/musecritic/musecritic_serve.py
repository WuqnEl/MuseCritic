#!/usr/bin/env python3
"""Single-GPU MuseCritic service used by Muse-GRPO."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torchaudio
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


SCORE_KEYS = [
    "Coherence",
    "Musicality",
    "Memorability",
    "Clarity",
    "Naturalness",
]
GENERATION_KWARGS = {
    "do_sample": False,
    "num_beams": 1,
    "use_cache": True,
}
_AUDIO_TAG = re.compile(r"\n?<audio>\n?", re.IGNORECASE)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "MuseCritic"
    messages: List[ChatMessage]
    audios: List[str] = Field(min_length=1, max_length=1)
    max_tokens: int = Field(default=4096, ge=1)
    temperature: float = 0.0


def _load_audio(source: str, sample_rate: int):
    if os.path.isfile(source):
        waveform, original_sample_rate = torchaudio.load(source)
    else:
        payload = source.split(",", 1)[1] if source.startswith("data:") and "," in source else source
        try:
            audio_bytes = base64.b64decode(payload, validate=True)
        except (ValueError, base64.binascii.Error) as exc:
            raise ValueError("Audio must be a readable local path or base64-encoded data.") from exc
        waveform, original_sample_rate = torchaudio.load(io.BytesIO(audio_bytes))

    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if original_sample_rate != sample_rate:
        waveform = torchaudio.functional.resample(
            waveform,
            orig_freq=original_sample_rate,
            new_freq=sample_rate,
        )
    return waveform.squeeze(0).cpu().numpy()


def _user_prompt(messages: List[ChatMessage]) -> str:
    for message in messages:
        if message.role == "user" and message.content.strip():
            return _AUDIO_TAG.sub("", message.content).strip()
    raise ValueError("A non-empty user message is required.")


class MuseCriticServer:
    def __init__(self, model_path: Path, device: torch.device, default_max_tokens: int):
        self.model_path = model_path
        self.device = device
        self.default_max_tokens = default_max_tokens
        self.model = None
        self.processor = None
        # FastAPI may dispatch synchronous requests concurrently. Serialize GPU inference
        # because this deployment intentionally hosts one model on one GPU.
        self.inference_lock = threading.Lock()
        self.app = FastAPI(title="MuseCritic Server", version="1.0.0")
        self._setup_routes()

    def load_model(self) -> None:
        required_files = (
            "configuration_moss_audio.py",
            "modeling_moss_audio.py",
            "processing_moss_audio.py",
        )
        missing = [name for name in required_files if not (self.model_path / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"MuseCritic model directory is missing required files: {missing}"
            )

        deploy_dir = Path(__file__).resolve().parent
        # Keep the deployment's model.py ahead of optional files in the weight directory,
        # while still exposing the bundled MOSS-Audio modules to that model implementation.
        for path in (self.model_path, deploy_dir):
            path_str = str(path)
            if path_str not in sys.path:
                sys.path.insert(0, path_str)

        from model import MuseCritic
        from processing_moss_audio import MossAudioProcessor

        self.processor = MossAudioProcessor.from_pretrained(
            str(self.model_path),
            local_files_only=True,
            enable_time_marker=False,
        )
        self.model, loading_info = MuseCritic.from_pretrained(
            str(self.model_path),
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            local_files_only=True,
            output_loading_info=True,
        )
        if any(loading_info.values()):
            raise RuntimeError(f"Checkpoint structure mismatch: {loading_info}")
        self.model = self.model.to(device=self.device, dtype=torch.bfloat16)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, prompt: str, audio_source: str, max_new_tokens: int) -> Dict[str, Any]:
        if self.model is None or self.processor is None:
            raise RuntimeError("MuseCritic is not loaded.")

        waveform = _load_audio(
            audio_source,
            sample_rate=int(self.processor.config.mel_sr),
        )
        inputs = self.processor(
            text=prompt,
            audios=[waveform],
            return_tensors="pt",
        ).to(self.device)
        if inputs.get("audio_data") is not None:
            inputs["audio_data"] = inputs["audio_data"].to(torch.bfloat16)
        inputs["audio_input_mask"] = inputs["input_ids"] == self.processor.audio_token_id

        prediction = self.model.predict_critic_reward(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            audio_data=inputs.get("audio_data"),
            audio_data_seqlens=inputs.get("audio_data_seqlens"),
            audio_input_mask=inputs["audio_input_mask"],
            generation_kwargs={
                "max_new_tokens": max_new_tokens,
                **GENERATION_KWARGS,
            },
        )

        input_length = inputs["input_ids"].shape[1]
        generated_ids = prediction["generated_ids"][0, input_length:]
        critique = self.processor.decode(
            generated_ids,
            skip_special_tokens=True,
        ).strip()
        rewards = prediction["rewards"][0].detach().float().cpu().tolist()
        reward_scores = {
            key: float(value) for key, value in zip(SCORE_KEYS, rewards)
        }
        return {
            "infer_critic": critique,
            "reward_scores": reward_scores,
        }

    def _setup_routes(self) -> None:
        @self.app.get("/health")
        def health():
            return {
                "status": "healthy",
                "model_loaded": self.model is not None,
                "model_path": str(self.model_path),
                "device": str(self.device),
            }

        @self.app.get("/v1/models")
        def list_models():
            return {
                "object": "list",
                "data": [{
                    "id": "MuseCritic",
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "MuseCritic",
                }],
            }

        @self.app.post("/v1/chat/completions")
        def chat_completions(request: ChatCompletionRequest):
            try:
                prompt = _user_prompt(request.messages)
                max_tokens = request.max_tokens or self.default_max_tokens
                with self.inference_lock:
                    result = self.predict(prompt, request.audios[0], max_tokens)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc

            content = json.dumps(result, ensure_ascii=False)
            return {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": request.model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content,
                    },
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
            }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=os.getenv("MUSE_CRITIC_MODEL_DIR"),
        help="Path to the self-contained MuseCritic model directory.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    args = parser.parse_args()

    if args.model is None:
        parser.error("Set --model or MUSE_CRITIC_MODEL_DIR.")
    model_path = args.model.expanduser().resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(f"MuseCritic model directory not found: {model_path}")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    server = MuseCriticServer(model_path, device, args.max_new_tokens)
    server.load_model()
    uvicorn.run(server.app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
