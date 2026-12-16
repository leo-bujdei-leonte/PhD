"""Build egolife_frames_index.json from the local EgoLife/frames copy (built 2026-12-15 as
C:/Users/tudor/git/EgoLife/egolife_frames_index.json: 911,916 frames; 2 clip folders have no frames.json).

Same format and times as PhD/avp/k8s/scripts/egolife_frames.py `index`, but reads the per-clip
frames.json manifests under <frames_root>/<identity>/DAY<d>/<clip>/ (no .mp4 clips needed).

    python build_local_index.py <frames_root> <out.json>
"""

import json
import os
import re
import sys
from pathlib import Path

IDENTITIES = ("A1_JAKE", "A2_ALICE", "A3_TASHA", "A4_LUCIA", "A5_KATRINA", "A6_SHURE")
CLIP_RE = re.compile(r"^DAY(\d+)_(A\d+_[A-Z]+)_(\d{8})$")


def clip_start_seconds(stem: str) -> tuple[int, float]:
    m = CLIP_RE.match(stem)
    if not m:
        raise ValueError(stem)
    hh, mm, ss, ff = (int(m.group(3)[i : i + 2]) for i in (0, 2, 4, 6))
    return int(m.group(1)), hh * 3600 + mm * 60 + ss + ff / 100


def time_int(seconds: float) -> str:
    cs = int(round(seconds * 100))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h:02d}{m:02d}{s:02d}{c:02d}"


def main() -> None:
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    index, no_manifest, missing_jpg = {}, 0, 0
    for ident in IDENTITIES:
        entries = []
        for day_dir in sorted((root / ident).glob("DAY*")):
            for clip in sorted(
                p for p in day_dir.iterdir() if p.is_dir() and CLIP_RE.match(p.name)
            ):
                man = clip / "frames.json"
                if not man.exists():
                    no_manifest += 1
                    continue
                day, start = clip_start_seconds(clip.name)
                for k, t in json.loads(man.read_text()):
                    p = clip / f"{k:02d}.jpg"
                    entries.append(
                        {
                            "day": f"DAY{day}",
                            "time": time_int(start + t),
                            "path": str(p),
                        }
                    )
        entries.sort(key=lambda e: (int(e["day"][3:]), int(e["time"])))
        index[ident] = entries
        print(f"{ident}: {len(entries)} frames", flush=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(index))
    os.replace(tmp, out)
    print(
        f"wrote {out}: {sum(map(len, index.values()))} frames; {no_manifest} clip dirs without frames.json"
    )


if __name__ == "__main__":
    main()
