from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import transformers
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import Trainer

TRAIN_CODE_PATH = Path("/path/to/MuseCritic/train")
MOSS_AUDIO_SOURCE_PATH = Path("/path/to/MOSS-Audio")
MOSS_AUDIO_MODEL_PATH = "/path/to/MOSS-Audio-8B-Instruct"
TRAIN_DATA_PATH = "/path/to/MuseCritic/dataset/rm_train.jsonl"
TRAIN_OUTPUT_PATH = "/path/to/MuseCritic/train/output"
DEEPSPEED_CONFIG_PATH = "/path/to/MuseCritic/train/zero3.json"

if str(MOSS_AUDIO_SOURCE_PATH) not in sys.path:
    sys.path.insert(0, str(MOSS_AUDIO_SOURCE_PATH))
if str(TRAIN_CODE_PATH) not in sys.path:
    sys.path.insert(0, str(TRAIN_CODE_PATH))

from src.audio_io import load_audio  # noqa: E402
from src.processing_moss_audio import MossAudioProcessor  # noqa: E402

from model import MuseCritic  # noqa: E402

# Qwen3/MOSS-Audio conversation format, aligned with MOSS-Audio/finetune/finetune.py.
# These static token IDs match the original training implementation.
IM_START_ID = 151644
IM_END_ID = 151645
AUDIO_TOKEN_ID = 151654
AUDIO_START_ID = 151669
AUDIO_END_ID = 151670
SYSTEM_IDS = [IM_START_ID, 8948, 198, 2610, 525, 264, 10950, 17847, 13, IM_END_ID, 198]
USER_AUDIO_START_IDS = [IM_START_ID, 872, 198, AUDIO_START_ID]
AUDIO_END_NL_IDS = [AUDIO_END_ID, 198]
TURN_BOUNDARY_IDS = [IM_END_ID, 198, IM_START_ID, 77091, 198]
SCORE_KEYS = ["Coherence", "Musicality", "Memorability", "Clarity", "Naturalness"]
_AUDIO_TAG = re.compile(r"\n?<audio>\n?", re.IGNORECASE)


def build_lora_target_pattern(lora_on_audio_encoder: bool) -> str:
    target = (
        r"language_model\.layers\.\d+\.(self_attn|mlp)\."
        r"(q_proj|k_proj|v_proj|o_proj|up_proj|gate_proj|down_proj)"
    )
    if lora_on_audio_encoder:
        target += r"|audio_encoder\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj)"
    return target


def _strip_audio_placeholder(text: str) -> str:
    return _AUDIO_TAG.sub("", text or "").strip()


def parse_record(row: Dict[str, Any]) -> Tuple[str, str, str, List[float]]:
    if "messages" in row:
        messages = row.get("messages", [])
        audios = row.get("audios", [])
        user_text = ""
        assistant_text = ""
        for msg in messages:
            if msg.get("role") == "user" and not user_text:
                user_text = _strip_audio_placeholder(msg.get("content", ""))
            if msg.get("role") == "assistant" and not assistant_text:
                assistant_text = msg.get("content", "") or ""
        audio_path = audios[0] if audios else ""
    else:
        conversation = row.get("conversation", [])
        user_parts, assistant_parts = [], []
        audio_path = ""
        for msg in conversation:
            mt = msg.get("message_type")
            role = msg.get("role")
            content = msg.get("content", "")
            if mt == "audio" and role == "user" and not audio_path:
                audio_path = content
            elif mt == "text" and role == "user":
                user_parts.append(content)
            elif mt == "text" and role == "assistant":
                assistant_parts.append(content)
        user_text = "\n".join(user_parts).strip()
        assistant_text = "\n".join(assistant_parts).strip()

    score_dict = row.get("expert_score", {})
    scores = [float(score_dict[k]) for k in SCORE_KEYS]
    return audio_path, user_text, assistant_text, scores


class MuseScoreDataset(Dataset):
    def __init__(self, data_path: str, processor: MossAudioProcessor, max_len: int = 8192):
        self.max_len = max_len
        self.processor = processor
        self.tok = processor.tokenizer

        self.rows: List[Dict[str, Any]] = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[idx]
        audio_path, prompt, critic, scores = parse_record(row)
        if not audio_path:
            raise ValueError(f"Sample {idx} is missing an audio path")

        sr = int(self.processor.config.mel_sr)
        wav = load_audio(audio_path, sample_rate=sr)
        mel = self.processor._extract_mel(wav)
        n_audio_tokens = self.processor._conv3_downsample_len(int(mel.shape[-1]))
        audio_ids = self.processor._build_audio_placeholder_ids(n_audio_tokens)

        prompt_ids = self.tok.encode(prompt, add_special_tokens=False) if prompt else []
        critic_ids = self.tok.encode(critic, add_special_tokens=False) if critic else []

        input_ids = (
            SYSTEM_IDS
            + USER_AUDIO_START_IDS
            + audio_ids
            + AUDIO_END_NL_IDS
            + prompt_ids
            + TURN_BOUNDARY_IDS
            + critic_ids
            + [IM_END_ID]
        )
        # With enable_time_marker=False, every audio ID is AUDIO_TOKEN_ID, so this
        # mask is equivalent to [True] * len(audio_ids).
        audio_mask = (
            [False] * len(SYSTEM_IDS)
            + [False] * len(USER_AUDIO_START_IDS)
            + [True] * len(audio_ids)
            + [False]
            * (len(AUDIO_END_NL_IDS) + len(prompt_ids) + len(TURN_BOUNDARY_IDS) + len(critic_ids) + 1)
        )

        input_ids = input_ids[: self.max_len]
        audio_mask = audio_mask[: self.max_len]
        seq_len = len(input_ids)
        pad_len = self.max_len - seq_len

        actual_audio_tokens = sum(1 for m in audio_mask if m)
        if actual_audio_tokens < n_audio_tokens:
            mel = mel[:, : actual_audio_tokens * 8]

        out = {
            "input_ids": torch.tensor(input_ids + [self.tok.pad_token_id] * pad_len, dtype=torch.long),
            "attention_mask": torch.tensor([1] * seq_len + [0] * pad_len, dtype=torch.long),
            "audio_data": mel,
            "audio_data_seqlens": torch.tensor(mel.shape[-1], dtype=torch.long),
            "audio_input_mask": torch.tensor(audio_mask + [False] * pad_len, dtype=torch.bool),
            "expert_score": torch.tensor(scores, dtype=torch.float32),
            "raw_prompt": prompt,
            "raw_critic": critic,
            "audio_path": audio_path,
        }
        return out


class MuseCollator:
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_audio_len = max(int(x["audio_data"].shape[-1]) for x in features)
        audio_batch = []
        audio_seqlens = []
        for x in features:
            audio = x["audio_data"]
            t = int(audio.shape[-1])
            if t < max_audio_len:
                pad = torch.zeros((audio.shape[0], max_audio_len - t), dtype=audio.dtype)
                audio = torch.cat([audio, pad], dim=-1)
            audio_batch.append(audio)
            audio_seqlens.append(x["audio_data_seqlens"])

        return {
            "input_ids": torch.stack([x["input_ids"] for x in features], dim=0),
            "attention_mask": torch.stack([x["attention_mask"] for x in features], dim=0),
            "audio_data": torch.stack(audio_batch, dim=0),
            "audio_data_seqlens": torch.stack(audio_seqlens, dim=0),
            "audio_input_mask": torch.stack([x["audio_input_mask"] for x in features], dim=0),
            "expert_score": torch.stack([x["expert_score"] for x in features], dim=0),
        }


class MuseTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        loss = outputs.loss
        if loss is None:
            raise RuntimeError("The model forward pass did not return a loss")

        if self.is_world_process_zero():
            step = int(getattr(self.state, "global_step", -1))
            pred = outputs.rewards.detach().float().cpu()
            gt = inputs["expert_score"].detach().float().cpu()
            print(
                f"[step={step}] loss={float(loss.detach().float()):.6f} "
                f"pred={pred[0].tolist()} gt={gt[0].tolist()}"
            )
        return (loss, outputs) if return_outputs else loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        type=str,
        default=MOSS_AUDIO_MODEL_PATH,
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default=TRAIN_DATA_PATH,
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=TRAIN_OUTPUT_PATH,
    )
    parser.add_argument(
        "--deepspeed",
        type=str,
        default=DEEPSPEED_CONFIG_PATH,
    )
    parser.add_argument('--local_rank', type=int, default=-1)
    parser.add_argument("--max_len", type=int, default=10000)
    parser.add_argument("--max_shard_size", type=str, default="5GB")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_on_audio_encoder", action="store_true")
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--num_train_epochs", type=int, default=10)
    parser.add_argument("--save_total_limit", type=int, default=1)
    args = parser.parse_args()

    processor = MossAudioProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        enable_time_marker=False,
    )
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    dataset = MuseScoreDataset(args.data_path, processor=processor, max_len=args.max_len)

    model = MuseCritic.from_backbone_pretrained(args.model_path, reward_dims=5)
    lora_target = build_lora_target_pattern(args.lora_on_audio_encoder)
    model.backbone_model = get_peft_model(
        model.backbone_model,
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            target_modules=lora_target,
            lora_dropout=0.0,
            task_type="FEATURE_EXTRACTION",
        ),
    )
    model.reward_head.requires_grad_(True)
    model.train()

    train_args = transformers.TrainingArguments(
        output_dir=args.output_dir,
        report_to="tensorboard",
        bf16=True,
        num_train_epochs=args.num_train_epochs,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        learning_rate=args.learning_rate,
        weight_decay=0.1,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=1,
        save_strategy="epoch",
        seed=args.seed,
        remove_unused_columns=False,
        deepspeed=args.deepspeed,
        logging_first_step=True,
        save_total_limit=args.save_total_limit,
        dataloader_num_workers=0,
    )

    trainer = MuseTrainer(
        model=model,
        args=train_args,
        train_dataset=dataset,
        data_collator=MuseCollator(),
    )
    trainer.train()

    final_dir = os.path.join(args.output_dir, "final_model")
    trainer.model.save_pretrained(final_dir, max_shard_size=args.max_shard_size)
    processor.tokenizer.save_pretrained(final_dir)
    print(f"Training complete. Model saved to: {final_dir}")


if __name__ == "__main__":
    main()
