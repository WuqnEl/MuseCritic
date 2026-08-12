# Dataset

This directory contains the JSONL metadata used by MuseCritic.

| File | Purpose |
|---|---|
| `sft_train.jsonl` | Stage-I supervised fine-tuning data for critique generation. |
| `rm_train.jsonl` | Stage-II reward-modeling data with self-generated critiques and expert mean ratings. |
| `test.jsonl` | Held-out in-domain test set. |

Each record contains a rubric prompt, the corresponding aesthetic critique, an
`audios` field, and five-dimensional `expert_score` annotations. The audio and
expert ratings originate from
[ASLP-lab/SongEval](https://github.com/ASLP-lab/SongEval).

Example schema:

```json
{
  "messages": [
    {"role": "user", "content": "<rubric prompt>\n<audio>"},
    {"role": "assistant", "content": "<five-dimensional critique>"}
  ],
  "audios": ["/path/to/SongEval/audio/example.wav"],
  "expert_score": {
    "Coherence": 4.0,
    "Musicality": 4.0,
    "Memorability": 3.75,
    "Clarity": 4.25,
    "Naturalness": 4.0
  }
}
```

Download the data from SongEval and replace `/path/to/SongEval/audio/` with the
local audio directory. The training and evaluation code relies on the following
score keys:

```text
Coherence, Musicality, Memorability, Clarity, Naturalness
```
