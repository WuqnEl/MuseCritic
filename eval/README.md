# Evaluation

## In-domain SongEval evaluation

`compute_corr.py` compares MuseCritic predictions with expert mean ratings on
the five SongEval dimensions and reports:

- Mean squared error (MSE)
- Linear correlation coefficient (LCC / Pearson correlation)
- Spearman rank correlation coefficient (SRCC)
- Kendall's tau (KTAU)

Run:

```bash
python eval/compute_corr.py \
  --infer_path /path/to/predictions.jsonl \
  --gt_path /path/to/MuseCritic/dataset/test.jsonl
```

The prediction file `predictions.jsonl` must contain `file_path` and a
five-dimensional `model_infer` dictionary. The ground-truth file `test.jsonl`
must contain the matching audio path in `audios` and ratings in
`expert_score`.

## Out-of-domain MusicArena evaluation

`music_arena.jsonl` contains 733 pairwise examples from the MusicArena test
set for out-of-domain preference evaluation. Each JSONL record has the
following schema:

```json
{
  "audio1": "MusicArena_data/audio_files/...-a.mp3",
  "audio2": "MusicArena_data/audio_files/...-b.mp3",
  "preference": "A"
}
```

The fields are defined as follows:

| Field | Description |
|---|---|
| `audio1` | Path to the first candidate song. |
| `audio2` | Path to the second candidate song. |
| `preference` | MusicArena's human preference label: `A` selects `audio1`, while `B` selects `audio2`. |

The metadata contains 355 `A` preferences and 378 `B` preferences. Download
the corresponding audio files from the
[MusicArena dataset](https://huggingface.co/datasets/music-arena/music-arena-dataset/tree/main/audio_files)
and preserve the directory layout shown in `audio1` and `audio2`, or replace
these relative paths with paths to your local copies before evaluation.

For a pairwise reward-model evaluation, score `audio1` and `audio2`
independently, select the song with the higher score, and report preference
accuracy against `preference`. A score tie should be counted as incorrect.
