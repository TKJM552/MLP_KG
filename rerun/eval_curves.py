#!/usr/bin/env python3
"""Aggregate per-checkpoint accuracies and losses for M4 or M2 runs.

Uses upstream `eval_qa.eval_items` for 100% faithful exact-match scoring across all
five probe types: id_atomic, ood_atomic, train_inferred, test_inferred_iid, test_inferred_ood.
"""

import argparse
import csv
import json
import os
import re
import sys
from typing import Dict, List, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from eval_qa import eval_items

SPLIT_ORDER = [
    "id_atomic",
    "ood_atomic",
    "train_inferred",
    "test_inferred_iid",
    "test_inferred_ood",
]


def _parse_step(folder_name: str) -> Optional[int]:
    m = re.match(r"^checkpoint-(\d+)(?:-epoch-\d+)?$", folder_name)
    return int(m.group(1)) if m else None


def _load_eval_losses(run_dir: str) -> Dict[int, float]:
    csv_path = os.path.join(run_dir, "training_progress_scores.csv")
    if not os.path.isfile(csv_path):
        return {}
    out: Dict[int, float] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                step = int(float(row["global_step"]))
                eval_loss = float(row["eval_loss"])
                if eval_loss >= 0:
                    out[step] = eval_loss
            except (KeyError, ValueError):
                continue
    return out


def aggregate_run(run_dir: str, pred_filename: str = "all_items.json") -> Dict:
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    eval_losses = _load_eval_losses(run_dir)
    checkpoints = []
    for name in os.listdir(run_dir):
        step = _parse_step(name)
        if step is None:
            continue
        pred_path = os.path.join(run_dir, name, pred_filename)
        if os.path.isfile(pred_path):
            checkpoints.append((step, name, pred_path))
    checkpoints.sort(key=lambda x: x[0])

    rows: List[Dict] = []
    for step, folder_name, pred_path in checkpoints:
        with open(pred_path, "r", encoding="utf-8") as f:
            items = json.load(f)
        acc_lists = eval_items(items)
        row: Dict[str, object] = {
            "step": step,
            "checkpoint": folder_name,
            "eval_loss": eval_losses.get(step, None),
        }
        for split in SPLIT_ORDER:
            if split in acc_lists and len(acc_lists[split]) > 0:
                row[split] = round(sum(acc_lists[split]) / len(acc_lists[split]), 6)
                row[f"{split}_n"] = len(acc_lists[split])
            else:
                row[split] = None
                row[f"{split}_n"] = 0
        # Include any non-standard split types if present
        for split, vals in sorted(acc_lists.items()):
            if split not in SPLIT_ORDER and len(vals) > 0:
                row[split] = round(sum(vals) / len(vals), 6)
                row[f"{split}_n"] = len(vals)
        rows.append(row)

    summary: Dict[str, object] = {
        "run_dir": os.path.abspath(run_dir),
        "num_checkpoints": len(rows),
    }
    if rows:
        summary["first_step"] = rows[0]["step"]
        summary["last_step"] = rows[-1]["step"]
        summary["final"] = {s: rows[-1].get(s) for s in SPLIT_ORDER}
        iid_valid = [(r["step"], r["test_inferred_iid"]) for r in rows if r.get("test_inferred_iid") is not None]
        if iid_valid:
            best_step, best_acc = max(iid_valid, key=lambda x: x[1])
            summary["peak_test_inferred_iid"] = {"step": best_step, "acc": best_acc}
            for thresh in (0.5, 0.9, 0.95):
                hit = next((s for s, a in iid_valid if a >= thresh), None)
                summary[f"first_step_iid_ge_{thresh:.2f}"] = hit

    return {"summary": summary, "curves": rows}


def write_outputs(result: Dict, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "curves.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")

    rows = result["curves"]
    csv_path = os.path.join(out_dir, "curves.csv")
    fieldnames = ["step", "checkpoint", "eval_loss"] + SPLIT_ORDER + [f"{s}_n" for s in SPLIT_ORDER]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def print_table(result: Dict) -> None:
    rows = result["curves"]
    if not rows:
        print("No checkpoints with predictions found.")
        return
    header = (
        f"{'step':>8} | {'id_atom':>7} | {'ood_atom':>8} | "
        f"{'trn_inf':>7} | {'iid_tst':>7} | {'ood_tst':>7} | {'eval_loss':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        def fmt(v):
            return f"{v:.4f}" if isinstance(v, (int, float)) else "   -   "
        loss_s = f"{r['eval_loss']:.4f}" if isinstance(r.get("eval_loss"), (int, float)) else "    -    "
        print(
            f"{r['step']:>8} | {fmt(r.get('id_atomic')):>7} | {fmt(r.get('ood_atomic')):>8} | "
            f"{fmt(r.get('train_inferred')):>7} | {fmt(r.get('test_inferred_iid')):>7} | "
            f"{fmt(r.get('test_inferred_ood')):>7} | {loss_s:>9}"
        )
    print("\nSummary:")
    print(json.dumps(result["summary"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate accuracy & loss curves across checkpoints.")
    parser.add_argument("--run_dir", required=True, type=str, help="Directory containing checkpoint-* folders.")
    parser.add_argument("--out_dir", default=None, type=str, help="Where to save curves.csv/json (defaults to --run_dir).")
    parser.add_argument("--fn", default="all_items.json", type=str, help="Prediction JSON filename inside each checkpoint.")
    args = parser.parse_args()

    result = aggregate_run(args.run_dir, pred_filename=args.fn)
    out_dir = args.out_dir or args.run_dir
    write_outputs(result, out_dir)
    print_table(result)
    print(f"\nSaved curves to {os.path.join(out_dir, 'curves.csv')} and curves.json")


if __name__ == "__main__":
    main()
