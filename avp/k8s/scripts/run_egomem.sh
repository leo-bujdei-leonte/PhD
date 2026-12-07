#!/bin/bash
# Pod entrypoint of eval-egomem.yaml: EgoMemReason (500 MCQs over EgoLife's week of egocentric
# video, arXiv 2605.09874) with a local Qwen3-VL. Runs in the vllm/vllm-openai image, on the AVP
# PVC (/pvc) with the EgoLife PVC at /pvc/data/EgoLife, scripts in /scripts.
#
#   1. setup (one pod at a time, the AVP jobs' lock dir): EgoMemReason @ EGOMEM_COMMIT, the public
#      annotations @ EGOMEM_ANNO_REVISION as /pvc/anno/egomem.json, the AVP venv, Qwen3-VL weights
#   2. serve_qwen3vl.py on localhost:8000, images only (MAX_IMAGES per request, no videos)
#   3. WORKERS x one runner on shards POD_INDEX*WORKERS .. +WORKERS-1 of PODS*WORKERS:
#        MODE=baseline  egomem_baseline.py: FRAMES uniform frames from the week's start to the
#                       query time, one call (the paper's Qwen-3-VL-8B row: 256; its default: 1024)
#        MODE=avp       egomem_avp.py: the benchmark authors' AVP port (512 frames per
#                       observation, 3 rounds, 1024-frame budget, 384 px frames)
#   4. merge_egomem.py: submission.json for the leaderboard Space's Score tab (score_egomem.py),
#      over everything finished so far (all pods)
#
# Frames come from the 1-fps pool and index built by egolife_frames.py; PARTIAL_DATA=1 (smoke
# tests only) indexes whatever is extracted so far into the run directory instead.
# Everything lands in /pvc/runs/$RUN_NAME; the same RUN_NAME resumes (answered questions skipped).
set -euo pipefail
step() { echo; echo "================ $* [$(date -u +%H:%M:%S)] ================"; }

W=/pvc
S=/scripts
REPO=$W/EgoMemReason
VENV=$W/venv-avp
EGOLIFE=$W/data/EgoLife
ANN=$W/anno/egomem.json
: "${MODE:?}" "${MODEL:?}" "${EGOMEM_COMMIT:?}" "${EGOMEM_ANNO_REVISION:?}"
POD_INDEX=${POD_INDEX:-0}; PODS=${PODS:-1}; WORKERS=${WORKERS:-4}
case "$MODE" in
  baseline) DEFAULT_NAME=$(basename "$MODEL")-egomem-baseline-${FRAMES:?}f ;;
  avp) DEFAULT_NAME=$(basename "$MODEL")-egomem-avp ;;
  *) echo "MODE must be baseline or avp, not $MODE"; exit 1 ;;
esac
RUN_NAME=${RUN_NAME:-$DEFAULT_NAME}
RUN=$W/runs/$RUN_NAME
INDEX=$EGOLIFE/egolife_frames_index.json
[ -z "${PARTIAL_DATA:-}" ] || INDEX=$RUN/partial_frames_index.json
mkdir -p "$RUN/logs"
TAG=pod${POD_INDEX}-$(date -u +%m%dT%H%M)

# Shard assignment depends on PODS*WORKERS and LIMIT, so a run must keep them.
SHARDS=$((PODS * WORKERS))
if [ -f "$RUN/shards.json" ]; then
  python3 - "$RUN/shards.json" "$SHARDS" "${LIMIT:-0}" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
if (s["num_shards"], s["limit"]) != (int(sys.argv[2]), int(sys.argv[3])):
    sys.exit(f"run was started with num_shards={s['num_shards']} limit={s['limit']}; use those or a new RUN_NAME")
PY
else
  echo "{\"num_shards\": $SHARDS, \"limit\": ${LIMIT:-0}, \"bench\": \"egomem\", \"mode\": \"$MODE\", \"frames\": \"${FRAMES:-}\", \"model\": \"$MODEL\"}" > "$RUN/shards.json"
fi

step "Setup"
LOCK=$W/.avp-setup.lock
until mkdir "$LOCK" 2>/dev/null; do
  if [ -n "$(find "$LOCK" -maxdepth 0 -mmin +60 2>/dev/null)" ]; then
    echo "taking over stale $LOCK"; rmdir "$LOCK" 2>/dev/null || true; continue
  fi
  echo "waiting for another pod's setup ($LOCK)"; sleep 30
done
trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT
python3 "$S/fetch_avp.py" "$EGOMEM_COMMIT" "$REPO" Ziyang412/EgoMemReason
if [ ! -f "$VENV/.complete" ]; then  # the AVP jobs' venv (run_avp.sh); the port needs the same
  rm -rf "$VENV"
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --no-cache-dir google-genai==2.7.0 av==19.0.2 \
    opencv-python-headless==4.14.0.94 "numpy<2.4" pillow tqdm requests
  touch "$VENV/.complete"
fi
python3 -c 'import transformers.models.qwen3_vl' 2>/dev/null || pip install -q --no-cache-dir "transformers==4.57.1"
python3 -c 'import os, huggingface_hub as h; print("weights:", h.snapshot_download(os.environ["MODEL"]))'
if [ ! -f "$ANN" ] || ! grep -q "$EGOMEM_ANNO_REVISION" "$ANN.revision" 2>/dev/null; then
  mkdir -p "$(dirname "$ANN")"
  python3 - "$ANN" <<'PY'
import json, os, sys
from huggingface_hub import hf_hub_download
p = hf_hub_download("Ted412/EgoMemReason", "annotations_public.jsonl", repo_type="dataset",
                    revision=os.environ["EGOMEM_ANNO_REVISION"])
qs = [json.loads(ln) for ln in open(p) if ln.strip()]
assert len(qs) == 500, len(qs)
json.dump(qs, open(sys.argv[1] + ".tmp", "w"))
os.replace(sys.argv[1] + ".tmp", sys.argv[1])
print(f"{len(qs)} questions -> {sys.argv[1]}")
PY
  echo "$EGOMEM_ANNO_REVISION" > "$ANN.revision"
fi
# The full index is built once, by the first pod after extraction (it refuses while the download
# or any clip's extraction is unfinished, failing this pod).
if [ -z "${PARTIAL_DATA:-}" ] && [ ! -f "$INDEX" ]; then
  "$VENV/bin/python" "$S/egolife_frames.py" index --root "$EGOLIFE" \
    || { echo "FAILED: frames not ready (prepare-egolife.yaml, extract-egolife.yaml)"; exit 1; }
fi
rmdir "$LOCK"; trap - EXIT
if [ -n "${PARTIAL_DATA:-}" ]; then
  "$VENV/bin/python" "$S/egolife_frames.py" index --root "$EGOLIFE" --out "$INDEX" --allow-missing
fi
python3 -c 'import vllm, transformers, torch; print("vllm", vllm.__version__, "| transformers", transformers.__version__, "| torch", torch.__version__)'

step "Qwen3-VL server ($MODEL)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python3 "$S/serve_qwen3vl.py" --model "$MODEL" --port 8000 --max-model-len "$MAX_MODEL_LEN" \
  --max-videos 0 --max-images "$MAX_IMAGES" > "$RUN/logs/server-$TAG.log" 2>&1 &
SERVER=$!
until python3 -c 'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)' 2>/dev/null; do
  if ! kill -0 $SERVER 2>/dev/null; then tail -60 "$RUN/logs/server-$TAG.log"; echo "FAILED: server exited"; exit 1; fi
  sleep 10
done
echo "server up"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 60 > "$RUN/logs/gpu-$TAG.log" 2>&1 &
GPULOG=$!

step "$MODE workers: shards $((POD_INDEX * WORKERS))..$((POD_INDEX * WORKERS + WORKERS - 1)) of $SHARDS"
# Each worker prepares images with a few threads; the 16 CPUs are shared with the server.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pids=()
for ((w = 0; w < WORKERS; w++)); do
  sid=$((POD_INDEX * WORKERS + w))
  common=(--ann "$ANN" --index "$INDEX" --out "$RUN" --shard-id "$sid" --num-shards "$SHARDS" --limit "${LIMIT:-0}")
  if [ "$MODE" = baseline ]; then
    "$VENV/bin/python" -u "$S/egomem_baseline.py" "${common[@]}" --frames "$FRAMES" \
      >> "$RUN/logs/shard_$(printf %03d $sid).log" 2>&1 &
  else
    "$VENV/bin/python" -u "$S/egomem_avp.py" "${common[@]}" --repo "$REPO" \
      >> "$RUN/logs/shard_$(printf %03d $sid).log" 2>&1 &
  fi
  pids+=($!)
done
# Wait for the workers; if the server dies, stop them and fail the pod so the Job retries (resumes).
progress() {
  "$VENV/bin/python" -c 'import sys; sys.path.insert(0, "/scripts"); from pathlib import Path; import merge_egomem as M
print(sum(1 for r in M.collect(Path(sys.argv[1])).values() if r.get("pred") and not r.get("error")))' "$RUN" 2>/dev/null || echo "?"
}
tick=0
while :; do
  alive=0
  for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
  [ $alive = 1 ] || break
  if ! kill -0 $SERVER 2>/dev/null; then
    echo "FAILED: server exited while workers were running"; tail -60 "$RUN/logs/server-$TAG.log"
    kill "${pids[@]}" 2>/dev/null || true; exit 1
  fi
  [ $((tick % 10)) != 0 ] || echo "[$(date -u +%H:%M:%S)] questions answered so far (all pods): $(progress)"
  tick=$((tick + 1))
  sleep 30
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
kill $SERVER $GPULOG 2>/dev/null || true

step "Results so far"
"$VENV/bin/python" "$S/merge_egomem.py" "$RUN" --ann "$ANN"
[ $fail = 0 ] || { echo "FAILED: a worker exited non-zero (see $RUN/logs/shard_*.log)"; exit 1; }
