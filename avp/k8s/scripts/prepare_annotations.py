#!/usr/bin/env python3
"""Point AVP's shipped annotation templates at the videos on the PVC.

    python prepare_annotations.py --bench videomme --anno-dir /pvc/ActiveVideoPerception/avp/eval_anno \
        --data /pvc/data --out /pvc/anno/videomme.json

AVP's README: "Download the videos from each benchmark's original source and fill in the "path"
field for each sample". The templates (avp/eval_anno/) hold relative paths (LVBench,
LongVideoBench) or none at all (Video-MME, which has videoID). Each sample gets the absolute
path of the video with that file name under <data>/<Bench>/; nothing else changes, and the
sample order is kept (shards and results refer to positions in this file). Fails if any video
is missing, unless --allow-missing (then those samples are dropped and listed).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

BENCHES = {
    # bench: (template, data dir)
    "lvbench": ("eval_lvbench.json", "LVBench"),
    "videomme": ("eval_videomme.json", "VideoMME"),
    "lvb": ("eval_lvb.json", "LongVideoBench"),
}
VIDEO_EXT = (".mp4", ".mkv", ".webm", ".avi", ".mov")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--bench", required=True, choices=sorted(BENCHES))
    ap.add_argument("--anno-dir", required=True, type=Path)
    ap.add_argument("--data", default="/pvc/data", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument(
        "--partial",
        action="store_true",
        help="use whatever videos are there while the download still runs (smoke tests); implies --allow-missing",
    )
    a = ap.parse_args()
    a.allow_missing |= a.partial

    template, dirname = BENCHES[a.bench]
    root = a.data / dirname
    if not a.partial and not (root / ".complete").exists():
        sys.exit(
            f"{root}/.complete not found: run prepare-data.yaml for {a.bench} first"
        )
    index: dict[str, str] = {}
    for dirpath, dirnames, files in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != "temp_clips"]
        for f in files:
            if f.lower().endswith(VIDEO_EXT):
                index.setdefault(f, os.path.join(dirpath, f))

    samples = json.load(open(a.anno_dir / template))
    out, missing = [], set()
    for s in samples:
        name = os.path.basename(s["path"]) if s.get("path") else f"{s['videoID']}.mp4"
        path = index.get(name)
        if path is None:
            missing.add(name)
            continue
        out.append({**s, "path": path})
    print(
        f"{a.bench}: {len(samples)} samples over {len(set(index[os.path.basename(s['path'])] for s in out))} videos; "
        f"{len(missing)} videos missing ({len(samples) - len(out)} samples)"
    )
    if missing:
        print("missing:", sorted(missing)[:20])
        if not a.allow_missing:
            sys.exit(1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp")
    json.dump(out, open(tmp, "w"))
    os.replace(tmp, a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
