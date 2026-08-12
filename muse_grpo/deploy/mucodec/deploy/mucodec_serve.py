#!/usr/bin/env python3
"""Single-GPU MuCodec HTTP service for decoding audio-token sequences."""

from __future__ import annotations

import argparse
import base64
import io
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional

import torch
import torchaudio
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator


_DEPLOY_DIR = Path(__file__).resolve().parent
_MUCODEC_ROOT = _DEPLOY_DIR.parent
os.chdir(_MUCODEC_ROOT)
for path in (_MUCODEC_ROOT, _DEPLOY_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from generate import MuCodec  # noqa: E402
from mucodec_config import (  # noqa: E402
    MUCODEC_CKPT_PATH,
    MUCODEC_DECODE_DURATION,
    MUCODEC_DECODE_GUIDANCE_SCALE,
    MUCODEC_DECODE_STEPS,
    MUCODEC_LAYER_NUM,
    MUCODEC_SAMPLE_RATE,
)


AUDIO_TOKEN_PATTERN = re.compile(r"<AUDIO_(\d+)>")


def extract_audio_codes(text: str) -> List[int]:
    return [int(value) for value in AUDIO_TOKEN_PATTERN.findall(text or "")]


class DecodeRequest(BaseModel):
    tokens: Optional[List[int]] = Field(None, description="Audio token IDs.")
    completion: Optional[str] = Field(
        None,
        description="Rollout text containing <AUDIO_*> tokens.",
    )
    num_steps: int = Field(MUCODEC_DECODE_STEPS, ge=1)
    guidance_scale: float = MUCODEC_DECODE_GUIDANCE_SCALE
    duration: float = Field(MUCODEC_DECODE_DURATION, gt=0)

    @model_validator(mode="after")
    def resolve_tokens(self):
        if self.tokens:
            return self
        if self.completion:
            self.tokens = extract_audio_codes(self.completion)
            if self.tokens:
                return self
            raise ValueError("No <AUDIO_*> tokens were found in completion.")
        raise ValueError("Provide tokens or completion.")


class DecodeResponse(BaseModel):
    audio_base64: str
    sample_rate: int
    duration: float
    channels: int
    token_count: int
    inference_time: float


class MuCodecServer:
    def __init__(self, model_path: str, device: str, layer_num: int):
        self.model_path = model_path
        self.device = device
        self.layer_num = layer_num
        self.model: Optional[MuCodec] = None
        self.inference_lock = threading.Lock()
        self.app = FastAPI(title="MuCodec Server", version="1.0.0")
        self._setup_routes()

    def _setup_routes(self) -> None:
        @self.app.get("/health")
        def health():
            return {
                "status": "healthy",
                "model_loaded": self.model is not None,
                "model_path": self.model_path,
                "device": self.device,
            }

        @self.app.get("/v1/models")
        def list_models():
            return {
                "object": "list",
                "data": [{
                    "id": "mucodec",
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "mucodec",
                }],
            }

        @self.app.post("/v1/audio/decode", response_model=DecodeResponse)
        @self.app.post("/v1/audio/generation", response_model=DecodeResponse)
        def decode_audio(request: DecodeRequest) -> DecodeResponse:
            if self.model is None:
                raise HTTPException(status_code=503, detail="MuCodec is not loaded.")
            if not request.tokens:
                raise HTTPException(status_code=400, detail="tokens cannot be empty.")

            start_time = time.time()
            try:
                with self.inference_lock:
                    wave = self._decode_tokens(request)
                inference_time = time.time() - start_time

                buffer = io.BytesIO()
                torchaudio.save(
                    buffer,
                    wave.cpu(),
                    MUCODEC_SAMPLE_RATE,
                    format="wav",
                )
                audio_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
                channels = wave.shape[0] if wave.dim() > 1 else 1
                num_samples = wave.shape[-1]
                return DecodeResponse(
                    audio_base64=audio_base64,
                    sample_rate=MUCODEC_SAMPLE_RATE,
                    duration=num_samples / MUCODEC_SAMPLE_RATE,
                    channels=channels,
                    token_count=len(request.tokens),
                    inference_time=inference_time,
                )
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Decode failed: {exc}") from exc

    def _decode_tokens(self, request: DecodeRequest) -> torch.Tensor:
        codes = torch.tensor(request.tokens, dtype=torch.long).view(1, 1, -1)
        wave = self.model.code2sound(
            codes,
            prompt=None,
            duration=request.duration,
            guidance_scale=request.guidance_scale,
            num_steps=request.num_steps,
            disable_progress=True,
        )
        if wave.dim() == 3:
            wave = wave[0]
        return wave

    def load_model(self) -> None:
        self.model = MuCodec(
            model_path=self.model_path,
            layer_num=self.layer_num,
            load_main_model=True,
            device=self.device,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", "-m", default=MUCODEC_CKPT_PATH)
    parser.add_argument("--device", "-d", default="cuda:0")
    parser.add_argument("--layer-num", type=int, default=MUCODEC_LAYER_NUM)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", "-p", type=int, default=8003)
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"MuCodec checkpoint not found: {args.model}")
    if not os.path.isfile(_MUCODEC_ROOT / "muq_dev" / "muq.pt"):
        raise FileNotFoundError("Missing MuCodec/muq_dev/muq.pt")
    if not os.path.isfile(_MUCODEC_ROOT / "tools" / "audioldm_48k.pth"):
        raise FileNotFoundError("Missing MuCodec/tools/audioldm_48k.pth")

    device = args.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    server = MuCodecServer(args.model, device, args.layer_num)
    server.load_model()
    uvicorn.run(server.app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
