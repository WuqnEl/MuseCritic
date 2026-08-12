# Inference

`infer.py` runs MuseCritic inference on long-form songs.

## Usage

1. Download the MuseCritic checkpoint.
2. Modify the following paths in `infer.py`:

```python
INFER_CODE_PATH = Path("/path/to/MuseCritic/infer")
DEFAULT_MODEL_PATH = Path("/path/to/MuseCritic")
DEFAULT_INPUT_PATH = Path("/path/to/MuseCritic/infer/examples/input.jsonl")
DEFAULT_OUTPUT_PATH = Path("/path/to/MuseCritic/infer/examples/output.jsonl")
```

3. Update the `audios` path in `examples/input.jsonl`.
4. Run:

```bash
python infer/infer.py
```

Alternatively, override the paths and generation length from the command line:

```bash
python infer/infer.py \
  --model-path /path/to/MuseCritic \
  --input /path/to/input.jsonl \
  --output /path/to/output.jsonl \
  --device cuda:0 \
  --max-new-tokens 4096
```

The output contains the generated critique and five-dimensional reward scores.
