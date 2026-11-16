#!/usr/bin/env bash
# Smoke test: short run, checkpoint, resume, runtime checks. Deletes its checkpoints at the end.
#
#   bash project_a/smoke_test.sh            on the GPU box: full phi=9.0 data, one epoch (747 steps, not 200:
#                                           the upstream loop only stops at epoch ends)
#   TINY=1 bash project_a/smoke_test.sh     on a laptop CPU: 3,200 examples, 100 steps
#
# Run A trains from scratch and saves at S and 2S. Run B resumes from A's checkpoint at S and saves at 2S.
# Resume works if B's eval loss at 2S is close to A's at 2S (and not stuck at A's value at S).
set -euo pipefail
cd "$(dirname "$0")/.."
source project_a/env.sh
: "${PYTHON:=python}"
: "${TINY:=}"
export PYTHON

SMOKE=saved_models/_smoke
rm -rf "$SMOKE" && mkdir -p "$SMOKE"

if [ -n "$TINY" ]; then
  export DATA="$SMOKE/data" CPU=1 BATCH=64
  S=50   # 3200 / 64 = 50 steps per epoch
  "$PYTHON" - <<'EOF'
import json, os, shutil
src, dst = "data/composition.2000.200.9.0", "saved_models/_smoke/data"
os.makedirs(dst)
train = json.load(open(f"{src}/train.json"))
json.dump(train[:1600] + train[-1600:], open(f"{dst}/train.json", "w"))   # atomic + two-hop
json.dump(json.load(open(f"{src}/valid.json"))[:64], open(f"{dst}/valid.json", "w"))
test = json.load(open(f"{src}/test.json"))
json.dump(test[::60], open(f"{dst}/test.json", "w"))
shutil.copy(f"{src}/vocab.json", dst)
EOF
else
  export DATA=data/composition.2000.200.9.0
  S=250  # 382000 / 512 -> 747 steps per epoch
fi
export SAVE_STEP=$S DENSE_UNTIL=-1 MAX_STEPS=$((2 * S - 1))

echo "===== run A: fresh, checkpoints at $S and $((2 * S)) ====="
START=$(date +%s)
OUT="$SMOKE/A" bash project_a/train.sh > "$SMOKE/A.log" 2>&1 || { tail -30 "$SMOKE/A.log"; exit 1; }
echo "run A took $(( $(date +%s) - START )) s"

echo "===== run B: resume from A/checkpoint-$S ====="
OUT="$SMOKE/B" RESUME_FROM="$SMOKE/A/checkpoint-$S" bash project_a/train.sh > "$SMOKE/B.log" 2>&1 || { tail -30 "$SMOKE/B.log"; exit 1; }

"$PYTHON" project_a/runtime_checks.py --data_dir "$DATA" --checkpoint "$SMOKE/A/checkpoint-$S" 2>/dev/null | sed -n '/RUNTIME CHECKS/,$p'

echo "===== resume check ====="
"$PYTHON" - "$SMOKE" "$S" <<'EOF'
import csv, os, sys
smoke, S = sys.argv[1], int(sys.argv[2])
def losses(run):
    rows = csv.DictReader(open(os.path.join(smoke, run, "training_progress_scores.csv")))
    return {int(r["global_step"]): float(r["eval_loss"]) for r in rows if float(r["eval_loss"]) >= 0}
A, B = losses("A"), losses("B")
print("eval loss  A@{}: {:.4f}   A@{}: {:.4f}   B@{} (resumed): {:.4f}".format(S, A[S], 2 * S, A[2 * S], 2 * S, B.get(2 * S, float("nan"))))
ok = (2 * S in B) and (S not in B) and abs(B[2 * S] - A[2 * S]) < 0.5 * abs(A[S] - A[2 * S])
print("[{}] resume continues the step count and the training state".format("ok" if ok else "FAIL"))
sys.exit(0 if ok else 1)
EOF

echo "===== accuracy (expect near zero this early) ====="
"$PYTHON" project_a/curve.py --dir "$SMOKE/A"
grep -o "total number of optimized params: [0-9]*" "$SMOKE/A.log" | head -1

rm -rf "$SMOKE"/A/checkpoint-* "$SMOKE"/B/checkpoint-*   # ~1.2 GB each
echo "SMOKE TEST PASSED. Logs kept in $SMOKE/"
