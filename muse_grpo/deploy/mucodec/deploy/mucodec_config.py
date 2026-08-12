"""Static defaults for the MuCodec decoding service."""

import os


_MUCODEC_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MUCODEC_API_HOST = os.getenv("MUSE_MUCODEC_API_HOST", "0.0.0.0")
MUCODEC_API_PORT = int(os.getenv("MUSE_MUCODEC_API_PORT", "8003"))
MUCODEC_API_BASE = os.getenv(
    "MUSE_MUCODEC_API_BASE",
    f"http://127.0.0.1:{MUCODEC_API_PORT}/v1",
)
MUCODEC_CKPT_PATH = os.getenv(
    "MUSE_MUCODEC_CKPT",
    os.path.join(_MUCODEC_ROOT, "ckpt", "mucodec.pt"),
)
MUCODEC_LAYER_NUM = int(os.getenv("MUSE_MUCODEC_LAYER_NUM", "7"))
MUCODEC_DECODE_DURATION = float(os.getenv("MUSE_DECODE_DURATION", "40.96"))
MUCODEC_DECODE_STEPS = int(os.getenv("MUSE_DECODE_STEPS", "50"))
MUCODEC_DECODE_GUIDANCE_SCALE = float(
    os.getenv("MUSE_DECODE_GUIDANCE_SCALE", "1.5")
)
MUCODEC_SAMPLE_RATE = 48000
