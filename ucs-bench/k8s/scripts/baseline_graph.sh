#!/bin/bash
# Qwen3-VL-8B baseline (64 uniform frames) + DirectMe retrieval (graph text, keyframes).
# Logic and caveats are in baseline_graph.py.
#
#   baseline_graph.sh <run> <num-shards>     run: subset | full
# VARIANTS (comma list of frames,text,text_kf) defaults to all three for subset, text,text_kf
# for full. Shard index comes from JOB_COMPLETION_INDEX; videos are split by question count
# (greedy, largest first). Resumable: finished questions are kept in shard-<i>.jsonl.
#
# Needs: the baseline's frame index (/pvc/runs/baselines/frames_1fps, written by baseline.sh)
# and the Objects365 DirectMe result (/pvc/runs/o365/full/full.json, written by o365.sh).
# Output: /pvc/runs/baseline_graph/<run>/{shard-<i>.jsonl,logs/,done/,<run>.json}
set -euo pipefail
RUN=$1; NSHARDS=$2
IDX=${JOB_COMPLETION_INDEX:-0}
MODEL=${VLM_MODEL:-Qwen/Qwen3-VL-8B-Instruct}
if [ "$RUN" = subset ]; then VARIANTS=${VARIANTS:-frames,text,text_kf}; else VARIANTS=${VARIANTS:-text,text_kf}; fi
REPO=/pvc/UCS-Bench
QAS=$REPO/data/UCS-Bench/QAs
FR=/pvc/runs/baselines/frames_1fps
DM=/pvc/runs/o365/full/full.json
O=/pvc/runs/baseline_graph/$RUN
export CLIP_PATH=$REPO/ckpts/clip-vit-base-patch32 UCS_REPO=$REPO
log() { echo "[$(date -u +%H:%M:%S)] [bg $RUN/$IDX] $*"; }

[ -f /pvc/.prepare-complete ] && [ -s "$DM" ] || { echo "PVC not prepared or $DM missing" >&2; exit 1; }
source /pvc/venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p "$O"/{logs,done}

W=$(mktemp -d)
if [ "$RUN" = subset ]; then cat /pvc/ucs-eval/videos_subset.txt > "$W/all.txt"
else cat /pvc/ucs-eval/shards/shard-*.txt > "$W/all.txt"; fi
python - "$W/all.txt" "$QAS" "$NSHARDS" "$IDX" > "$W/videos.txt" <<'PY'
import json, sys
vids, qas, n, i = open(sys.argv[1]).read().split(), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
size = {v: len(json.load(open(f"{qas}/{v}-mcq.json"))) for v in sorted(set(vids))}
load, part = [0] * n, [[] for _ in range(n)]
for v in sorted(size, key=lambda v: (-size[v], v)):
    k = min(range(n), key=lambda k: (load[k], k))
    load[k] += size[v]; part[k].append(v)
print("\n".join(sorted(part[i])))
print(f"shard {i}: {len(part[i])} videos, {load[i]} questions (all shards: {min(load)}-{max(load)})", file=sys.stderr)
PY
mkdir "$W/qas"
while read -r vid; do
  [ -s "$FR/$vid/index.jsonl" ] || { log "no frame index for $vid"; exit 1; }
  ln -s "$QAS/$vid-mcq.json" "$W/qas/"
done < "$W/videos.txt"
log "$(grep -c . "$W/videos.txt") videos, model $MODEL, variants $VARIANTS"

cd "$REPO"
python /scripts/baseline_graph.py run --qa_dir "$W/qas" --frames_dir "$FR" --directme "$DM" \
  --out "$O/shard-$IDX.jsonl" --model_path "$MODEL" --variants "$VARIANTS" 2>&1 \
  | tee -a "$O/logs/shard-$IDX.log" | grep --line-buffered -E '^\[bg|Error|Traceback|WARN' || true
n_done=$(grep -c . "$O/shard-$IDX.jsonl" || true)
n_want=$(python -c 'import json,sys; print(sum(len(json.load(open(f))) for f in sys.argv[1:]))' "$W"/qas/*.json)
[ "$n_done" -eq "$n_want" ] || { log "only $n_done/$n_want questions written"; exit 1; }
touch "$O/done/shard-$IDX"
log "shard done: $n_done questions"

# Last shard to finish merges; mkdir is the lock.
if [ "$(ls "$O/done" | wc -l)" -ge "$NSHARDS" ] && mkdir "$O/merge.lock" 2>/dev/null; then
  python /scripts/baseline_graph.py merge "$O/$RUN.json" $(seq -f "$O/shard-%g.jsonl" 0 $((NSHARDS - 1)))
fi
