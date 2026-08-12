#!/usr/bin/env python3
"""Run MuseCritic on one audio example."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torchaudio


INFER_CODE_PATH = Path(
    "/path/to/MuseCritic/infer"
)
DEFAULT_MODEL_PATH = Path("/path/to/MuseCritic")
DEFAULT_INPUT_PATH = Path(
    "/path/to/MuseCritic/infer/examples/input.jsonl"
)
DEFAULT_OUTPUT_PATH = Path(
    "/path/to/MuseCritic/infer/examples/output.jsonl"
)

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


def load_components(model_path: Path):
    """Import model code and processor files without a separate backbone."""
    required_files = (
        "configuration_moss_audio.py",
        "modeling_moss_audio.py",
        "processing_moss_audio.py",
    )
    missing_files = [name for name in required_files if not (model_path / name).is_file()]
    if missing_files:
        raise FileNotFoundError(
            f"MuseCritic directory is missing required files: {missing_files}"
        )

    for path in (INFER_CODE_PATH, model_path):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)

    from model import MuseCritic, MuseCriticConfig
    from processing_moss_audio import MossAudioProcessor

    return MuseCritic, MuseCriticConfig, MossAudioProcessor


def load_model(model_path: Path, device: torch.device):
    """Load backbone, LoRA, and reward-head weights from one MuseCritic directory."""
    MuseCritic, _, _ = load_components(model_path)
    model, loading_info = MuseCritic.from_pretrained(
        str(model_path),
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
        output_loading_info=True,
    )
    if any(loading_info.values()):
        raise RuntimeError(f"Checkpoint structure mismatch: {loading_info}")

    model = model.to(device=device, dtype=torch.bfloat16)
    model.eval()
    return model


def read_single_record(path: Path) -> Dict[str, Any]:
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}: {exc}"
                ) from exc

    if len(records) != 1:
        raise ValueError(
            f"Expected exactly one record in {path}, but found {len(records)}."
        )
    return records[0]


def parse_record(record: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    prompt = ""
    for message in record.get("messages", []):
        if isinstance(message, dict) and message.get("role") == "user":
            prompt = _AUDIO_TAG.sub("", str(message.get("content", ""))).strip()
            break

    audios = record.get("audios", [])
    if isinstance(audios, str):
        audio_path = audios
    elif isinstance(audios, list) and audios and isinstance(audios[0], str):
        audio_path = audios[0]
    else:
        audio_path = ""

    if not prompt:
        raise ValueError("The input record does not contain a non-empty user prompt.")
    if not audio_path:
        raise ValueError("The input record does not contain an audio path.")

    prompt = prompt.replace("AUDIO_PATH", audio_path)
    expert_score = record.get("expert_score", {})
    return audio_path, prompt, expert_score


def load_audio(path: str, sample_rate: int):
    waveform, original_sample_rate = torchaudio.load(path)
    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if original_sample_rate != sample_rate:
        waveform = torchaudio.functional.resample(
            waveform,
            orig_freq=original_sample_rate,
            new_freq=sample_rate,
        )
    return waveform.squeeze(0).cpu().numpy()


def build_inputs(processor, prompt: str, audio_path: str, device: torch.device):
    waveform = load_audio(audio_path, sample_rate=int(processor.config.mel_sr))
    inputs = processor(text=prompt, audios=[waveform], return_tensors="pt").to(device)
    if inputs.get("audio_data") is not None:
        inputs["audio_data"] = inputs["audio_data"].to(torch.bfloat16)
    inputs["audio_input_mask"] = inputs["input_ids"] == processor.audio_token_id
    return inputs


@torch.inference_mode()
def infer_one(
    model,
    processor,
    record: Dict[str, Any],
    device: torch.device,
    max_new_tokens: int,
) -> Dict[str, Any]:
    audio_path, prompt, expert_score = parse_record(record)
    inputs = build_inputs(processor, prompt, audio_path, device)

    prediction = model.predict_critic_reward(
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

    rewards = prediction["rewards"][0].detach().float().cpu().tolist()
    reward_dict = {key: float(value) for key, value in zip(SCORE_KEYS, rewards)}

    input_length = inputs["input_ids"].shape[1]
    generated_ids = prediction["generated_ids"][0, input_length:]
    critique = processor.decode(generated_ids, skip_special_tokens=True).strip()

    return {
        "file_path": audio_path,
        "model_infer": reward_dict,
        "expert_score": expert_score,
        "infer_critic": critique,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = args.model_path.resolve()
    input_path = args.input.resolve()
    output_path = args.output.resolve()

    if not model_path.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_path}")
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this model, but no CUDA device is available.")

    _, _, MossAudioProcessor = load_components(model_path)
    processor = MossAudioProcessor.from_pretrained(
        str(model_path),
        local_files_only=True,
        enable_time_marker=False,
    )
    model = load_model(model_path, device)

    result = infer_one(
        model=model,
        processor=processor,
        record=read_single_record(input_path),
        device=device,
        max_new_tokens=args.max_new_tokens,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        file.write(json.dumps(result, ensure_ascii=False) + "\n")

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
