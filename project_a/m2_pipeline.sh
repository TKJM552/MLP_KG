#!/usr/bin/env bash
# Started by launch_m2.sh inside tmux 'm2'. Trains R1, R2, R3, waits for the uploads, verifies, then ends the pod:
#   all verified -> env -u RUNPOD_API_KEY runpodctl pod delete (deleted, billing ends)
#   any failure  -> env -u RUNPOD_API_KEY runpodctl pod stop (GPU billing ends; /workspace with all checkpoints is kept)
cd "$(dirname "$0")/.."
source project_a/env.sh
: "${BODY_DIR:?}" "${MAX_STEPS:?}" "${UP:?}"
# RunPod puts RUNPOD_POD_ID in the main process only, not in SSH or tmux shells: read it from there.
# The pod's own RUNPOD_API_KEY cannot control the pod (Unauthorized, 2026-11-25), so runpodctl must use a key
# set with `runpodctl config --apiKey ...` (Tolga's), and never the env one.
for v in RUNPOD_POD_ID; do
  [ -n "${!v:-}" ] || { val=$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | sed -n "s/^$v=//p" | head -1); [ -n "$val" ] && export "$v=$val"; }
done
pod_ctl() {   # pod_ctl get|stop|delete : new runpodctl syntax, then the old one
  case "$1" in
    get)    env -u RUNPOD_API_KEY runpodctl pod get "$RUNPOD_POD_ID" >/dev/null 2>&1 || env -u RUNPOD_API_KEY runpodctl get pod "$RUNPOD_POD_ID" >/dev/null 2>&1 ;;
    stop)   env -u RUNPOD_API_KEY runpodctl pod stop "$RUNPOD_POD_ID" || env -u RUNPOD_API_KEY runpodctl stop pod "$RUNPOD_POD_ID" ;;
    delete) env -u RUNPOD_API_KEY runpodctl pod delete "$RUNPOD_POD_ID" || env -u RUNPOD_API_KEY runpodctl remove pod "$RUNPOD_POD_ID" ;;
  esac
}
say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }

end_pod() {   # $1 = delete | stop
  # decided now, not at launch: a RunPod key can be added with `runpodctl config --apiKey` at any time during the run
  if ! pod_ctl get; then
    say "PIPELINE DONE. Recommended action: $1 the pod. runpodctl has no working key here, so it must be done from outside"
    exit 0
  fi
  say "ending pod: $1"
  sync
  for i in 1 2 3 4 5; do
    pod_ctl "$1" && exit 0
    say "runpodctl $1 failed, retry in 60 s"; sleep 60
  done
  say "COULD NOT END THE POD. It is still billing."
  exit 1
}

wait_uploads() {   # wait until each run's last expected checkpoint is uploaded, at most $1 seconds
  local deadline=$(( $(date +%s) + $1 ))
  for r in "${@:2}"; do
    local last
    last=$(ls -d saved_models/m2-$r/checkpoint-* 2>/dev/null | sed 's/.*checkpoint-//' | sort -n | tail -1)
    [ -z "$last" ] && continue
    while [ ! -f "saved_models/m2-$r/checkpoint-$last/.uploaded" ]; do
      [ "$(date +%s)" -ge "$deadline" ] && { say "upload wait timed out for $r"; return 1; }
      sleep 30
    done
  done
}

for r in r1 r2 r3; do
  say "$r start"
  OUT=saved_models/m2-$r BODY="$BODY_DIR" MAX_STEPS="$MAX_STEPS" bash project_a/m2_run.sh $r > saved_models/m2-$r.log 2>&1
  rc=$?
  say "$r exit $rc"
  if [ $rc -ne 0 ]; then
    # one last upload pass of whatever exists, then stop (not delete) the pod
    python project_a/hf_upload.py --watch --once --dir saved_models/m2-$r $UP
    wait_uploads 1800 r1 r2 r3
    end_pod stop
  fi
done

wait_uploads 3600 r1 r2 r3 || end_pod stop
ok=1
for r in r1 r2 r3; do
  python project_a/hf_upload.py --verify --dir saved_models/m2-$r $UP > saved_models/m2-$r.verify.txt 2>&1 || ok=0
  say "$r verify: $(tail -1 saved_models/m2-$r.verify.txt)"
done
# the verify reports go up too, so they survive the pod
for r in r1 r2 r3; do
  python - <<EOF || true
from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj="saved_models/m2-$r.verify.txt", path_in_repo="m2/m2-$r/verify.txt",
                    repo_id="$HF_REPO", repo_type="model", commit_message="m2-$r verify")
EOF
done
python - <<EOF || true
from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj="saved_models/m2_pipeline.txt", path_in_repo="m2/pipeline.txt",
                    repo_id="$HF_REPO", repo_type="model", commit_message="m2 pipeline log")
EOF
if [ $ok -eq 1 ]; then end_pod delete; else end_pod stop; fi
