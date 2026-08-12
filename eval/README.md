# Evaluation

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
