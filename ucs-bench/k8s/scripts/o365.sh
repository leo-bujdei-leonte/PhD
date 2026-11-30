#!/bin/bash
# DirectMe + Qwen3-VL-8B on UCS-Bench with the authors' own pipeline, directme/eval/eval_ucsbench.py,
# at its defaults: Objects365 vocabulary (first 300 classes), YOLO-World v8m, score 0.15,
# detection on every frame, SAM2.1 hiera b+, DA3 giant over 300-frame chunks, rule-based scene
# tags; retrieval causal at the question time, top-32 objects, 10 m reach, <=32 CLIP-reranked
# keyframes, 512 px images. The run.sh pipeline instead used the README's 10 classes,
# v8s, stride 5, SAM2 tiny and examples/evaluate_ucsbench_vlm.py (4 keyframes, not causal).
#
#   o365.sh <run> <num-shards>      run: subset | full
# Shard index comes from JOB_COMPLETION_INDEX. Videos are split across shards by frame count
# (greedy, longest first) so shards take about as long. Each shard builds its graphs, then
# answers its questions; the last shard to finish merges. Resumable: complete graphs are kept.
#
# Graphs are shared by the subset and full runs: /pvc/runs/o365/graphs/<video>/
# Results: /pvc/runs/o365/<run>/{shard-<i>.json,logs/,done/,<run>.json}
# Frames: reuses the 1 fps JPEGs of the earlier run (/pvc/runs/full/frames, frame_000001 = 0 s).
set -euo pipefail
RUN=$1; NSHARDS=$2
IDX=${JOB_COMPLETION_INDEX:-0}
MODEL=${VLM_MODEL:-Qwen/Qwen3-VL-8B-Instruct}
REPO=/pvc/UCS-Bench
CK=$REPO/ckpts
FRAMES=/pvc/runs/full/frames
G=/pvc/runs/o365/graphs
O=/pvc/runs/o365/$RUN
export CLIP_PATH=$CK/clip-vit-base-patch32 UCS_REPO=$REPO
log() { echo "[$(date -u +%H:%M:%S)] [o365 $RUN/$IDX] $*"; }

[ -f /pvc/.prepare-complete ] || { echo "PVC not prepared" >&2; exit 1; }
apt-get update -qq && apt-get install -y -qq --no-install-recommends libgl1 libglib2.0-0 >/dev/null
source /pvc/venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p "$O"/{logs,done} "$G"

# Checkpoints the authors' defaults name that prepare.sh did not fetch. One pod downloads,
# the others wait for the marker.
if [ ! -f "$CK/.o365-complete" ]; then
  if mkdir "$CK/.o365.lock" 2>/dev/null; then
    trap 'rmdir "$CK/.o365.lock" 2>/dev/null || true' EXIT
    fetch() { [ -s "$2" ] || { python -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' "$1" "$2.part" && mv "$2.part" "$2"; }; }
    fetch https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8m-worldv2.pt "$CK/yolo/yolov8m-worldv2.pt"
    fetch https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt "$CK/sam2/sam2.1_hiera_base_plus.pt"
    # load_clip() wants safetensors (use_safetensors=True); main has only .bin, so take HF's
    # SFconvertbot conversion (PR #15) of the same weights.
    hf download openai/clip-vit-base-patch32 config.json preprocessor_config.json tokenizer.json \
      tokenizer_config.json vocab.json merges.txt special_tokens_map.json model.safetensors \
      --revision refs/pr/15 --local-dir "$CLIP_PATH" | tail -1
    test -s "$CLIP_PATH/model.safetensors"
    touch "$CK/.o365-complete"
    rmdir "$CK/.o365.lock"; trap - EXIT
  else
    for _ in $(seq 180); do [ -f "$CK/.o365-complete" ] && break; sleep 10; done
    [ -f "$CK/.o365-complete" ] || { log "timed out waiting for checkpoints"; exit 1; }
  fi
fi

W=$(mktemp -d)
if [ "$RUN" = subset ]; then cat /pvc/ucs-eval/videos_subset.txt > "$W/all.txt"
else cat /pvc/ucs-eval/shards/shard-*.txt > "$W/all.txt"; fi
python - "$W/all.txt" "$FRAMES" "$NSHARDS" "$IDX" > "$W/videos.txt" <<'PY'
import sys
from pathlib import Path
vids, frames, n, i = open(sys.argv[1]).read().split(), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
size = {v: sum(1 for _ in (frames / v).glob("frame_*.jpg")) for v in sorted(set(vids))}
load, part = [0] * n, [[] for _ in range(n)]
for v in sorted(size, key=lambda v: (-size[v], v)):
    k = min(range(n), key=lambda k: (load[k], k))
    load[k] += size[v]; part[k].append(v)
print("\n".join(sorted(part[i])))
print(f"shard {i}: {len(part[i])} videos, {load[i]} frames (all shards: {min(load)}-{max(load)})", file=sys.stderr)
PY

mkdir "$W/qas"
while read -r vid; do
  [ -f "$FRAMES/$vid/.complete" ] || { log "no frames for $vid"; exit 1; }
  ln -s "$REPO/data/UCS-Bench/QAs/$vid-mcq.json" "$W/qas/"
done < "$W/videos.txt"
log "$(grep -c . "$W/videos.txt") videos, model $MODEL"

ARGS=(--qa_dir "$W/qas" --model_path "$MODEL" --device_map cuda
      --frames_root "$FRAMES" --perception_work_root "$G"
      --da3_model_id "$CK/depth_anything_3/DA3NESTED-GIANT-LARGE-1.1"
      --yolo_weights "$CK/yolo/yolov8m-worldv2.pt"
      --classes_file "$REPO/directme/perception/adapters/Object.yaml"
      --sam2_checkpoint "$CK/sam2/sam2.1_hiera_base_plus.pt"
      --sam2_config configs/sam2.1/sam2.1_hiera_b+.yaml)
cd "$REPO"

log "phase 1: build graphs"
python /scripts/o365_driver.py build "${ARGS[@]}" --output "$W/build.json" 2>&1 \
  | tee -a "$O/logs/build-$IDX.log" | grep --line-buffered -E '^\[o365|Error|Traceback|WARN' || true
missing=$(while read -r v; do [ -f "$G/$v/.complete" ] || echo "$v"; done < "$W/videos.txt")
[ -z "$missing" ] || { log "graphs failed for: $missing"; exit 1; }

log "phase 2: answer questions"
python /scripts/o365_driver.py eval "${ARGS[@]}" --output "$O/shard-$IDX.json" 2>&1 \
  | tee "$O/logs/eval-$IDX.log" | grep --line-buffered -E '^\[FINAL\]|^\[SAVE\]|Error|Traceback|WARN' || true
[ -s "$O/shard-$IDX.json" ] || { log "no output written"; exit 1; }
touch "$O/done/shard-$IDX"
log "shard done: $(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["overall"])' "$O/shard-$IDX.json")"

# Last shard to finish merges; mkdir is the lock.
if [ "$(ls "$O/done" | wc -l)" -ge "$NSHARDS" ] && mkdir "$O/merge.lock" 2>/dev/null; then
  python - "$O" "$NSHARDS" "$O/$RUN.json" "$W/all.txt" <<'PY'
import json, sys
o, n, out, allv = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
shards = [json.load(open(f"{o}/shard-{i}.json")) for i in range(n)]
res = {}
for key in ("by_qtype", "by_category", "by_subcategory", "by_category_subcategory"):
    acc = {}
    for s in shards:
        for k, v in s[key].items():
            d = acc.setdefault(k, {"correct": 0, "total": 0})
            d["correct"] += v["correct"]; d["total"] += v["total"]
    for v in acc.values(): v["acc"] = v["correct"] / v["total"] if v["total"] else 0.0
    res[key] = acc
c = sum(s["overall"]["correct"] for s in shards); t = sum(s["overall"]["total"] for s in shards)
expected = sum(len(json.load(open(f"/pvc/UCS-Bench/data/UCS-Bench/QAs/{v}-mcq.json")))
               for v in sorted(set(open(allv).read().split())))
merged = {"overall": {"correct": c, "total": t, "acc": c / t if t else 0.0, "questions_in_qa_files": expected},
          **res, "details": [d for s in shards for d in s["details"]], "config": shards[0]["config"]}
json.dump(merged, open(out, "w"), indent=1, ensure_ascii=False)
print(f"[merge] overall {c}/{t} = {100 * c / t:.2f}% ({expected} questions in the QA files) -> {out}")
for k, v in sorted(res["by_category"].items()):
    print(f"[merge]   {k:<45} {v['correct']}/{v['total']} = {100 * v['acc']:.1f}%")
PY
fi
