import argparse
import json
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr


DIMENSIONS = ["Coherence", "Musicality", "Memorability", "Clarity", "Naturalness"]


def load_jsonl(path: str) -> List[dict]:
    rows: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as e:
                raise ValueError(f"Failed to parse JSON: {path}:{line_no}, error={e}") from e
    return rows


def build_aligned_lists(
    infer_rows: List[dict], gt_rows: List[dict]
) -> Dict[str, Tuple[List[float], List[float]]]:
    infer_map: Dict[str, Dict[str, float]] = {}
    for row in infer_rows:
        file_path = row.get("file_path")
        model_infer = row.get("model_infer")
        if not isinstance(file_path, str) or not isinstance(model_infer, dict):
            continue
        infer_map[file_path] = model_infer

    aligned: Dict[str, Tuple[List[float], List[float]]] = {
        d: ([], []) for d in DIMENSIONS
    }
    missing_infer = 0
    missing_dim = 0

    for row in gt_rows:
        audios = row.get("audios")
        annotation = row.get("expert_score")
        file_path = None
        if isinstance(audios, str):
            file_path = audios
        elif isinstance(audios, list) and len(audios) > 0 and isinstance(audios[0], str):
            file_path = audios[0]
        if not isinstance(file_path, str) or not isinstance(annotation, dict):
            continue

        pred = infer_map.get(file_path)
        if pred is None:
            missing_infer += 1
            continue

        sample_ok = True
        for d in DIMENSIONS:
            if d not in annotation or d not in pred:
                sample_ok = False
                break
        if not sample_ok:
            missing_dim += 1
            continue

        for d in DIMENSIONS:
            pre_list, gt_list = aligned[d]
            pre_list.append(float(pred[d]))
            gt_list.append(float(annotation[d]))

    if missing_infer > 0:
        print(f"[WARN] Skipped {missing_infer} ground-truth records without matching predictions.")
    if missing_dim > 0:
        print(f"[WARN] Skipped {missing_dim} records with missing score dimensions.")
    return aligned


def safe_corr(x: np.ndarray, y: np.ndarray, kind: str) -> float:
    if x.size == 0:
        return float("nan")
    if np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")

    if kind == "lcc":
        v, _ = pearsonr(x, y)
        return float(v)
    if kind == "srcc":
        v, _ = spearmanr(x, y)
        return float(v)
    if kind == "ktau":
        v, _ = kendalltau(x, y)
        return float(v)
    raise ValueError(f"Unknown corr kind: {kind}")


def compute_metrics(pre: List[float], gt: List[float]) -> Dict[str, float]:
    x = np.asarray(pre, dtype=np.float64)
    y = np.asarray(gt, dtype=np.float64)
    mse = float(np.mean((x - y) ** 2)) if x.size > 0 else float("nan")
    return {
        "MSE": mse,
        "LCC": safe_corr(x, y, "lcc"),
        "SRCC": safe_corr(x, y, "srcc"),
        "KTAU": safe_corr(x, y, "ktau"),
        "N": float(x.size),
    }


def print_table(result: Dict[str, Dict[str, float]]) -> None:
    print(f"{'Dimension':<14} {'MSE':>12} {'LCC':>12} {'SRCC':>12} {'KTAU':>12} {'N':>8}")
    print("-" * 74)
    for d in DIMENSIONS:
        m = result[d]
        print(
            f"{d:<14} "
            f"{m['MSE']:>12.6f} "
            f"{m['LCC']:>12.6f} "
            f"{m['SRCC']:>12.6f} "
            f"{m['KTAU']:>12.6f} "
            f"{int(m['N']):>8d}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute MSE, LCC, SRCC, and KTAU over five dimensions"
    )
    parser.add_argument(
        "--infer_path",
        type=str,
        default="/path/to/predictions.jsonl",
        help="JSONL file containing model predictions",
    )
    parser.add_argument(
        "--gt_path",
        type=str,
        default="/path/to/MuseCritic/dataset/test.jsonl",
        help="JSONL file containing ground-truth annotations",
    )
    args = parser.parse_args()

    infer_rows = load_jsonl(args.infer_path)
    gt_rows = load_jsonl(args.gt_path)
    aligned = build_aligned_lists(infer_rows, gt_rows)

    result: Dict[str, Dict[str, float]] = {}
    for d in DIMENSIONS:
        pre, gt = aligned[d]
        result[d] = compute_metrics(pre, gt)

    print_table(result)


if __name__ == "__main__":
    main()
