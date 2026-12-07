#!/bin/bash
# Pod entrypoint of eval.yaml: AVP (paper defaults R_max=3, tau_conf=0.7) on one benchmark with a
# local Qwen3-VL. Runs in the vllm/vllm-openai image, on the AVP PVC (/pvc), scripts in /scripts.
#
#   1. setup (one pod at a time, lock dir): AVP @ AVP_COMMIT, the workers' venv, Qwen3-VL weights,
#      /pvc/anno/$BENCH.json (AVP's template with the PVC's video paths)
#   2. serve_qwen3vl.py on localhost:8000 (vLLM, the pod's one GPU)
#   3. WORKERS x avp_local.py, each running AVP's evaluate_dataset on one shard; this pod runs
#      shards POD_INDEX*WORKERS .. +WORKERS-1 of PODS*WORKERS, so several pods can split a benchmark
#   4. merge_results.py: accuracy over everything finished so far (all pods)
# MODE=baseline runs baseline.py instead of avp_local.py in step 3: one Qwen3-VL call per question
# on BASELINE_FRAMES uniform frames at BASELINE_RES, no AVP loop (same server, sampler, scoring).
#
# Everything lands in /pvc/runs/$RUN_NAME. Rerunning with the same RUN_NAME resumes (finished
# questions are skipped); RETRY_ERRORS=1 reruns only errored questions.
set -euo pipefail
step() { echo; echo "================ $* [$(date -u +%H:%M:%S)] ================"; }

W=/pvc
S=/scripts
REPO=$W/ActiveVideoPerception
VENV=$W/venv-avp
: "${BENCH:?}" "${MODEL:?}" "${AVP_COMMIT:?}"
POD_INDEX=${POD_INDEX:-0}; PODS=${PODS:-1}; WORKERS=${WORKERS:-16}
RUN_NAME=${RUN_NAME:-$(basename "$MODEL")-$BENCH}
RUN=$W/runs/$RUN_NAME
ANN=$W/anno/$BENCH.json
# PARTIAL_DATA=1 (smoke tests only): use the videos downloaded so far, in a separate annotation.
[ -z "${PARTIAL_DATA:-}" ] || ANN=$RUN/$BENCH.partial.json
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
  echo "{\"num_shards\": $SHARDS, \"limit\": ${LIMIT:-0}, \"bench\": \"$BENCH\", \"model\": \"$MODEL\"}" > "$RUN/shards.json"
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
python3 "$S/fetch_avp.py" "$AVP_COMMIT" "$REPO"
if [ ! -f "$VENV/.complete" ]; then
  rm -rf "$VENV"
  python3 -m venv "$VENV"
  # google-genai pinned to the release current at AVP's last code change (2026-05-28); AVP
  # only uses its types here. av decodes frames, opencv is AVP's duration fallback.
  "$VENV/bin/pip" install -q --no-cache-dir google-genai==2.7.0 av==19.0.2 \
    opencv-python-headless==4.14.0.94 "numpy<2.4" pillow tqdm requests
  touch "$VENV/.complete"
fi
# vLLM 0.11.0's Qwen3-VL code uses transformers' Qwen3VLProcessor (transformers >= 4.57).
python3 -c 'import transformers.models.qwen3_vl' 2>/dev/null || pip install -q --no-cache-dir "transformers==4.57.1"
python3 -c 'import os, huggingface_hub as h; print("weights:", h.snapshot_download(os.environ["MODEL"]))'
if [ ! -f "$ANN" ]; then
  "$VENV/bin/python" "$S/prepare_annotations.py" --bench "$BENCH" --anno-dir "$REPO/avp/eval_anno" \
    --data "$W/data" --out "$ANN" ${PARTIAL_DATA:+--partial}
fi
rmdir "$LOCK"; trap - EXIT
python3 -c 'import vllm, transformers, torch; print("vllm", vllm.__version__, "| transformers", transformers.__version__, "| torch", torch.__version__)'

cat > "$RUN/config.json" <<EOF
{
  "project": "local", "location": ["local"],
  "model": "$MODEL", "plan_replan_model": "$MODEL", "execute_model": "$MODEL",
  "api_key": "", "default_media_resolution": "medium", "prefer_compressed": false,
  "debug": ${AVP_DEBUG:-false},
  "max_frame_low": ${MAX_FRAME_LOW}, "max_frame_medium": ${MAX_FRAME_MEDIUM}, "max_frame_high": ${MAX_FRAME_HIGH},
  "confidence_threshold": ${TAU}
}
EOF

step "Qwen3-VL server ($MODEL)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python3 "$S/serve_qwen3vl.py" --model "$MODEL" --port 8000 --max-model-len "$MAX_MODEL_LEN" \
  > "$RUN/logs/server-$TAG.log" 2>&1 &
SERVER=$!
until python3 -c 'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)' 2>/dev/null; do
  if ! kill -0 $SERVER 2>/dev/null; then tail -60 "$RUN/logs/server-$TAG.log"; echo "FAILED: server exited"; exit 1; fi
  sleep 10
done
echo "server up"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 60 > "$RUN/logs/gpu-$TAG.log" 2>&1 &
GPULOG=$!

step "${MODE:-avp} workers: shards $((POD_INDEX * WORKERS))..$((POD_INDEX * WORKERS + WORKERS - 1)) of $SHARDS"
pids=()
for ((w = 0; w < WORKERS; w++)); do
  sid=$((POD_INDEX * WORKERS + w))
  # One decode thread pair per worker; the 16 CPUs are shared by WORKERS processes + the server.
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  if [ "${MODE:-avp}" = baseline ]; then
    "$VENV/bin/python" -u "$S/baseline.py" --ann "$ANN" --out "$RUN" \
      --shard-id "$sid" --num-shards "$SHARDS" --limit "${LIMIT:-0}" \
      >> "$RUN/logs/shard_$(printf %03d $sid).log" 2>&1 &
  else
    "$VENV/bin/python" -u "$S/avp_local.py" --repo "$REPO" --ann "$ANN" --out "$RUN" \
      --shard-id "$sid" --num-shards "$SHARDS" --config "$RUN/config.json" \
      --max-turns "$MAX_TURNS" --tau "$TAU" --limit "${LIMIT:-0}" ${RETRY_ERRORS:+--retry-errors} \
      >> "$RUN/logs/shard_$(printf %03d $sid).log" 2>&1 &
  fi
  pids+=($!)
done
# Wait for the workers; if the server dies, stop them (they would only record errors) and fail
# the pod, so the Job retries and the shards resume.
tick=0
while :; do
  alive=0
  for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
  [ $alive = 1 ] || break
  if ! kill -0 $SERVER 2>/dev/null; then
    echo "FAILED: server exited while workers were running"; tail -60 "$RUN/logs/server-$TAG.log"
    kill "${pids[@]}" 2>/dev/null || true; exit 1
  fi
  if [ $((tick % 10)) = 0 ]; then
    echo "[$(date -u +%H:%M:%S)] results lines so far (all pods): $(cat "$RUN"/shard_*/part_*/results.jsonl 2>/dev/null | wc -l)"
  fi
  tick=$((tick + 1))
  sleep 30
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
kill $SERVER $GPULOG 2>/dev/null || true

step "Results so far"
"$VENV/bin/python" "$S/merge_results.py" "$RUN" --ann "$ANN" --bench "$BENCH" --limit "${LIMIT:-0}"
[ $fail = 0 ] || { echo "FAILED: a worker exited non-zero (see $RUN/logs/shard_*.log)"; exit 1; }
