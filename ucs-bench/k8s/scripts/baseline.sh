#!/bin/bash
# Qwen-VL baseline (no DirectMe) on UCS-Bench with the upstream script
# directme/eval/baselines/eval_qwen_vl.py, following directme/eval/baselines/README.md.
#
#   baseline.sh <run> <mode> <num-shards>
#     run:   subset | full          (same video lists as run.sh)
#     mode:  uniform | stream       (stream = --frame_select_mode clip_window, 300 s window)
# Shard index comes from JOB_COMPLETION_INDEX. K=64 frames (the paper's rows), as the README.
#
# Frames: reuses the 1 fps JPEGs run.sh already extracted to /pvc/runs/full/frames (long side
# <=1280 px; the script downsizes to <=512 px anyway) instead of the README's full-res PNG
# dump, which would not fit on the PVC. ffmpeg's frame_000001.jpg is t=0 s, so the index
# written here maps frame_%06d (n) -> sec n-1.
# transformers 5.x removed AutoModelForVision2Seq (which eval_qwen_vl.py imports); it is
# aliased to AutoModelForImageTextToText at runtime, leaving the upstream script unmodified.
#
# Output: /pvc/runs/baselines/<model>/<run>-<mode>/{shard-<i>.json,logs/,done/,<run>-<mode>.json}
# The last shard to finish merges the shard results into <run>-<mode>.json.
set -euo pipefail
RUN=$1; MODE=$2; NSHARDS=$3
IDX=${JOB_COMPLETION_INDEX:-0}
MODEL=${VLM_MODEL:-Qwen/Qwen3-VL-8B-Instruct}
K=${NUM_SAMPLES:-64}
REPO=/pvc/UCS-Bench
QAS=$REPO/data/UCS-Bench/QAs
SRC_FRAMES=/pvc/runs/full/frames
B=/pvc/runs/baselines
FR=$B/frames_1fps
O=$B/$(basename "$MODEL")/$RUN-$MODE
log() { echo "[$(date -u +%H:%M:%S)] [$RUN-$MODE/$IDX] $*"; }

case $MODE in
  uniform) SEL=(--frame_select_mode uniform) ;;
  stream)  SEL=(--frame_select_mode clip_window --clip_window_sec 300) ;;
  *) echo "mode must be uniform or stream" >&2; exit 1 ;;
esac
[ -f /pvc/.prepare-complete ] || { echo "PVC not prepared" >&2; exit 1; }
source /pvc/venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p "$O"/{logs,done} "$FR"

W=$(mktemp -d)
if [ "$RUN" = subset ]; then cat /pvc/ucs-eval/videos_subset.txt > "$W/all.txt"
else cat /pvc/ucs-eval/shards/shard-*.txt > "$W/all.txt"; fi
grep . "$W/all.txt" | sort | awk -v n="$NSHARDS" -v i="$IDX" '(NR-1)%n==i' > "$W/videos.txt"

# Per-shard QA dir (symlinks) + frame index for each video of this shard.
mkdir "$W/qas"
while read -r vid; do
  ln -s "$QAS/$vid-mcq.json" "$W/qas/"
  [ -f "$SRC_FRAMES/$vid/.complete" ] || { log "no frames for $vid"; continue; }
  if [ ! -s "$FR/$vid/index.jsonl" ]; then
    mkdir -p "$FR/$vid"
    ls "$SRC_FRAMES/$vid" | grep '^frame_[0-9]*\.jpg$' | sort | awk -v d="$SRC_FRAMES/$vid" \
      '{ n = substr($0, 7, 6) + 0; printf "{\"file\": \"%s/%s\", \"sec\": %d}\n", d, $0, n - 1 }' \
      > "$FR/$vid/index.jsonl.tmp"
    mv "$FR/$vid/index.jsonl.tmp" "$FR/$vid/index.jsonl"
  fi
done < "$W/videos.txt"
log "$(grep -c . "$W/videos.txt") videos, $(python -c 'import json,sys; print(sum(len(json.load(open(f))) for f in sys.argv[1:]))' "$W"/qas/*.json) questions, model $MODEL, K=$K"

cd "$REPO"
python - "$REPO/directme/eval/baselines/eval_qwen_vl.py" \
  --model_path "$MODEL" --qa_dir "$W/qas" --frames_dir "$FR" \
  --output "$O/shard-$IDX.json" --num_samples "$K" "${SEL[@]}" <<'PY' 2>&1 | tee "$O/logs/shard-$IDX.log"
import runpy, sys, transformers
transformers.AutoModelForVision2Seq = transformers.AutoModelForImageTextToText
script = sys.argv.pop(1)
sys.argv[0] = script
runpy.run_path(script, run_name="__main__")
PY
[ -s "$O/shard-$IDX.json" ] || { log "no output written"; exit 1; }
touch "$O/done/shard-$IDX"
log "shard done: $(python -c 'import json,sys; o=json.load(open(sys.argv[1]))["overall"]; print(o)' "$O/shard-$IDX.json")"

# Last shard to finish merges; mkdir is the lock.
if [ "$(ls "$O/done" | wc -l)" -ge "$NSHARDS" ] && mkdir "$O/merge.lock" 2>/dev/null; then
  python - "$O" "$NSHARDS" "$O/$RUN-$MODE.json" <<'PY'
import json, sys
from collections import defaultdict
o, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
shards = [json.load(open(f"{o}/shard-{i}.json")) for i in range(n)]
def add(dst, src):
    for k, v in src.items():
        d = dst.setdefault(k, {kk: vv for kk, vv in v.items() if kk not in ("correct", "total", "acc")} | {"correct": 0, "total": 0})
        d["correct"] += v["correct"]; d["total"] += v["total"]
res = {}
for key in ("by_qtype", "by_category", "by_subcategory", "by_qtype_category"):
    res[key] = {}
    for s in shards: add(res[key], s[key])
    for v in res[key].values(): v["acc"] = v["correct"] / v["total"] if v["total"] else 0.0
c = sum(s["overall"]["correct"] for s in shards); t = sum(s["overall"]["total"] for s in shards)
merged = {"overall": {"correct": c, "total": t, "acc": c / t if t else 0.0}, **res,
          "details": [d for s in shards for d in s["details"]],
          "frames_source": shards[0]["frames_source"], "frame_selection": shards[0]["frame_selection"]}
json.dump(merged, open(out, "w"), indent=2, ensure_ascii=False)
print(f"[merge] overall {c}/{t} = {100 * c / t:.2f}% -> {out}")
PY
fi
