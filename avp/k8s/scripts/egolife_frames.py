#!/usr/bin/env python3
"""EgoLife frame pool for EgoMemReason: 1 frame per second of every clip, as JPEG files plus the
frames index the benchmark's reference scripts read ({identity: [{"day", "time", "path"}]}).

    python egolife_frames.py extract --root /pvc/data/EgoLife --identity A1_JAKE --procs 8
    python egolife_frames.py index   --root /pvc/data/EgoLife      # -> <root>/egolife_frames_index.json

EgoMemReason (arXiv 2605.09874, github.com/Ziyang412/EgoMemReason) samples frames from such an
index: every frame up to the question's query time, then N uniformly spaced ones. Its authors'
frame pool and index are not released ("tens of TB"), so this rebuilds one from lmms-lab/EgoLife:
  - clips: <root>/<identity>/DAY<d>/DAY<d>_<identity>_<HHMMSSff>.mp4, 30 s, 1408x1408, 20 fps;
    the file name is the clip's start time (ff = hundredths of a second)
  - pool: the first decoded frame at or after each whole second of the clip (1 fps; the paper calls
    1 fps "dense" for week-long video), saved at 512x512 (the largest frame size any of the
    paper's settings use: the AVP port resizes frames to 256/384/512 squares, the Qwen3-VL baseline
    to <= 151,200 px) as <root>/frames/<identity>/DAY<d>/<clip>/<k>.jpg
  - index "time": the frame's wall-clock time as HHMMSScc (hundredths), like the authors' parser
    (eval_gemini_frames.parse_query_time) expects.
A clip's keyframes are 12.5 s apart, so every second of it costs nearly a full decode: extraction
decodes each clip once, sequentially (~3.5 s of CPU per clip, ~31 CPU-hours for all 32K clips).
Resumable: a clip with <clip>/frames.json is done.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

IDENTITIES = ("A1_JAKE", "A2_ALICE", "A3_TASHA", "A4_LUCIA", "A5_KATRINA", "A6_SHURE")
CLIP_RE = re.compile(r"^DAY(\d+)_(A\d+_[A-Z]+)_(\d{8})$")
FRAME_SIZE = 512
JPEG_QUALITY = 90


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def clip_start_seconds(stem: str) -> tuple[int, float]:
    m = CLIP_RE.match(stem)
    if not m:
        raise ValueError(f"not an EgoLife clip name: {stem}")
    hh, mm, ss, ff = (int(m.group(3)[i : i + 2]) for i in (0, 2, 4, 6))
    return int(m.group(1)), hh * 3600 + mm * 60 + ss + ff / 100


def time_int(seconds: float) -> str:
    cs = int(round(seconds * 100))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h:02d}{m:02d}{s:02d}{c:02d}"


def frame_dir(root: Path, clip: Path) -> Path:
    return root / "frames" / clip.parent.parent.name / clip.parent.name / clip.stem


def extract_clip(root: str, clip: str) -> tuple[str, int]:
    """Decode one clip; save the first frame at/after each whole second. Returns (clip, n saved)."""
    import av

    root_p, clip_p = Path(root), Path(clip)
    out = frame_dir(root_p, clip_p)
    manifest = out / "frames.json"
    if manifest.exists():
        return clip, -1
    out.mkdir(parents=True, exist_ok=True)
    saved = []
    try:
        with av.open(clip) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            s.codec_context.thread_count = 1
            nxt = 0
            for f in c.decode(s):
                t = float(f.time) if f.time is not None else nxt
                if t + 1e-6 < nxt:
                    continue
                k = int(t + 1e-6)
                buf = io.BytesIO()
                f.to_image(width=FRAME_SIZE, height=FRAME_SIZE).save(
                    buf, format="JPEG", quality=JPEG_QUALITY
                )
                p = out / f"{k:02d}.jpg"
                tmp = out / f".{k:02d}.jpg.tmp"
                tmp.write_bytes(buf.getvalue())
                os.replace(tmp, p)
                saved.append([k, round(t, 3)])
                nxt = k + 1
    except Exception as e:  # a corrupt clip: keep what decoded, note the error
        log(f"{clip}: {e!r} after {len(saved)} frames")
    tmp = out / ".frames.json.tmp"
    tmp.write_text(json.dumps(saved))
    os.replace(tmp, manifest)
    return clip, len(saved)


def clips_of(root: Path, identity: str) -> list[Path]:
    return sorted(
        p for p in (root / identity).glob("DAY*/*.mp4") if CLIP_RE.match(p.stem)
    )


def cmd_extract(a) -> None:
    """Extract every downloaded clip; with --follow, keep going until <root>/.complete (written by
    prepare_data.py when the download has finished) exists and nothing is left."""
    root = Path(a.root)
    idents = a.identity or list(IDENTITIES)
    while True:
        finished = (root / ".complete").exists()
        clips = [
            c
            for i in idents
            for c in clips_of(root, i)
            if not (frame_dir(root, c) / "frames.json").exists()
        ]
        log(f"{len(clips)} clips to extract for {idents} with {a.procs} processes")
        t0, n, frames = time.time(), 0, 0
        with ProcessPoolExecutor(a.procs) as ex:
            for f in as_completed(
                [ex.submit(extract_clip, str(root), str(c)) for c in clips]
            ):
                _, k = f.result()
                n += 1
                frames += max(k, 0)
                if n % 500 == 0 or n == len(clips):
                    log(
                        f"{n}/{len(clips)} clips, {frames} frames, {n / (time.time() - t0):.1f} clips/s"
                    )
        if not a.follow or (finished and not clips):
            break
        if not clips:
            time.sleep(60)


def cmd_index(a) -> None:
    root = Path(a.root)
    index, missing = {}, 0
    for ident in IDENTITIES:
        entries = []
        for clip in clips_of(root, ident):
            man = frame_dir(root, clip) / "frames.json"
            if not man.exists():
                missing += 1
                continue
            day, start = clip_start_seconds(clip.stem)
            for k, t in json.load(open(man)):
                entries.append(
                    {
                        "day": f"DAY{day}",
                        "time": time_int(start + t),
                        "path": str(frame_dir(root, clip) / f"{k:02d}.jpg"),
                    }
                )
        entries.sort(key=lambda e: (int(e["day"][3:]), int(e["time"])))
        index[ident] = entries
        log(f"{ident}: {len(entries)} frames")
    if missing and not a.allow_missing:
        sys.exit(
            f"{missing} clips not extracted yet (use --allow-missing for a partial index)"
        )
    if not a.allow_missing and not (root / ".complete").exists():
        sys.exit(
            f"the download is not complete (no {root / '.complete'}); use --allow-missing for a partial index"
        )
    out = Path(a.out or root / "egolife_frames_index.json")
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(index))
    os.replace(tmp, out)
    log(f"wrote {out}: {sum(map(len, index.values()))} frames, {missing} clips missing")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--root", default="/pvc/data/EgoLife")
    e.add_argument("--identity", action="append", choices=IDENTITIES)
    e.add_argument("--procs", type=int, default=os.cpu_count())
    e.add_argument(
        "--follow", action="store_true", help="wait for clips still downloading"
    )
    i = sub.add_parser("index")
    i.add_argument("--root", default="/pvc/data/EgoLife")
    i.add_argument("--out")
    i.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args()
    {"extract": cmd_extract, "index": cmd_index}[a.cmd](a)


if __name__ == "__main__":
    main()
