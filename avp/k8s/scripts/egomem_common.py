"""Shared pieces of the EgoMemReason runs (egomem_baseline.py, egomem_avp.py, merge_egomem.py).

Questions: Ted412/EgoMemReason annotations_public.jsonl (500, no answer keys; scored by the
benchmark's leaderboard Space). Frames: the EgoLife 1-fps pool and index from egolife_frames.py.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import time
from pathlib import Path

import requests

SERVER = os.environ.get("AVP_SERVER", "http://127.0.0.1:8000")
QUERY_TIME_RE = re.compile(
    r"^\s*DAY(\d+)\s*,\s*(\d{1,2}):(\d{2}):(\d{2})\s*$", re.IGNORECASE
)


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def load_questions(path: str) -> list[dict]:
    """The public annotations, as a list (JSON list, or the HF .jsonl)."""
    with open(path) as f:
        text = f.read()
    return (
        json.loads(text)
        if text.lstrip().startswith("[")
        else [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    )


def shard(qs: list[dict], shard_id: int, num_shards: int) -> list[dict]:
    """This shard's questions, as whole (identity, query_time) groups: the 500 questions fall into
    318 groups, and a group's questions see the same frames, so running them back to back in one
    worker lets the server's prefix cache skip the repeated image prefill. Groups go largest first
    to the least-loaded shard (by question count); order within a shard is that dealing order.
    """
    groups: dict[tuple, list] = {}
    for q in qs:
        groups.setdefault((q["identity"], q["query_time"]), []).append(q)
    load, mine = [0] * num_shards, []
    for key in sorted(groups, key=lambda k: (-len(groups[k]), k)):
        s = min(range(num_shards), key=lambda i: (load[i], i))
        load[s] += len(groups[key])
        if s == shard_id:
            mine.extend(groups[key])
    return mine


def parse_query_time(q: str) -> tuple[int, int]:
    """'DAY6, 13:11:38' -> (6, 13113800), as the reference scripts parse it."""
    m = QUERY_TIME_RE.match(q)
    if not m:
        raise ValueError(f"bad query_time {q!r}")
    return int(m.group(1)), int(m.group(2)) * 1000000 + int(m.group(3)) * 10000 + int(
        m.group(4)
    ) * 100


def frames_before(index: dict, identity: str, query_time: str) -> list[dict]:
    """Index entries of `identity` at or before the query time, in time order."""
    qd, qt = parse_query_time(query_time)
    out = [
        e
        for e in index.get(identity, [])
        if (int(e["day"][3:]), int(e["time"])) <= (qd, qt)
    ]
    out.sort(key=lambda e: (int(e["day"][3:]), int(e["time"])))
    return out


def uniform(entries: list, k: int) -> list:
    """np.linspace(0, n - 1, k, dtype=int) indices, as the reference image baselines sample."""
    n = len(entries)
    if n <= k:
        return list(entries)
    return (
        [entries[int(i * (n - 1) / (k - 1))] for i in range(k)]
        if k > 1
        else [entries[0]]
    )


def smart_resize(
    h: int, w: int, factor: int, min_pixels: int, max_pixels: int
) -> tuple[int, int]:
    """qwen_vl_utils / transformers smart_resize: sides multiples of factor, pixels in range."""
    hb, wb = (
        max(factor, round(h / factor) * factor),
        max(factor, round(w / factor) * factor),
    )
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb, wb = (
            math.floor(h / beta / factor) * factor,
            math.floor(w / beta / factor) * factor,
        )
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = (
            math.ceil(h * beta / factor) * factor,
            math.ceil(w * beta / factor) * factor,
        )
    return hb, wb


def qwen_image_jpeg(path: str, max_pixels: int) -> str:
    """What the reference Qwen3-VL script feeds the model for one frame, as base64 JPEG.

    process_vision_info (qwen_vl_utils, image_patch_size 14 by default) resizes to multiples of 28
    within max_pixels; Qwen3-VL's image processor then resizes to multiples of 32 (patch 16 x merge
    2, at least 65,536 px). Both steps here, so the server can take the image as is.
    """
    from PIL import Image

    im = Image.open(path).convert("RGB")
    h, w = smart_resize(im.height, im.width, 28, 4 * 28 * 28, max_pixels)
    im = im.resize((w, h), Image.BICUBIC)
    h, w = smart_resize(h, w, 32, 65536, 16777216)
    im = im.resize((w, h), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode()


def parse_choice(raw: str, options: dict) -> str | None:
    """The reference Qwen3-VL script's answer parser (evaluation/Qwen3VL/run_egolife_qwen3vl.py)."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text in options:
        return text
    for letter in re.findall(
        r"(?:option|answer|choice)\s*[:\-]?\s*\(?\s*([A-L])\s*\)?",
        text,
        flags=re.IGNORECASE,
    ):
        if letter.upper() in options:
            return letter.upper()
    for letter in re.findall(r"\b([A-L])\b", text, flags=re.IGNORECASE):
        if letter.upper() in options:
            return letter.upper()
    normalized = re.sub(r"[\s\.\,\!\?\:\;\(\)\[\]\{\}\"']", "", text).lower()
    for key, value in options.items():
        v = re.sub(r"[\s\.\,\!\?\:\;\(\)\[\]\{\}\"']", "", str(value)).lower()
        if v and v in normalized:
            return key
    return None


def post(
    body: dict, retry_seconds: int = int(os.environ.get("AVP_RETRY_SECONDS", 1800))
) -> dict:
    """POST /generate; retries while the server is starting or busy, raises on 4xx."""
    deadline, delay = time.time() + retry_seconds, 5
    while True:
        try:
            r = requests.post(SERVER + "/generate", json=body, timeout=3600)
            if r.status_code == 200:
                return r.json()
            if 400 <= r.status_code < 500:
                raise RuntimeError(
                    f"400 INVALID_ARGUMENT (local Qwen3-VL server): {r.text[:500]}"
                )
            err = f"{r.status_code}: {r.text[:300]}"
        except requests.RequestException as e:
            err = repr(e)
        if time.time() > deadline:
            raise RuntimeError(f"503 UNAVAILABLE (local Qwen3-VL server): {err}")
        time.sleep(delay)
        delay = min(2 * delay, 60)


def greedy(max_tokens: int) -> dict:
    """Greedy decoding (the reference scripts: greedy=true / Gemini temperature 0.0)."""
    return {
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "seed": 0,
    }


def done_results(shard_dir: Path) -> dict[int, dict]:
    """{example_id: latest result without error} over a shard's part_* files."""
    out: dict[int, dict] = {}
    for part in sorted(shard_dir.glob("part_*")):
        f = part / "results.jsonl"
        if not f.exists():
            continue
        for ln in open(f):
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if r.get("example_id") is not None and (
                not r.get("error") or r["example_id"] not in out
            ):
                out[r["example_id"]] = r
    return out


def next_part(shard_dir: Path) -> Path:
    k = len(list(shard_dir.glob("part_*"))) if shard_dir.exists() else 0
    p = shard_dir / f"part_{k:02d}"
    p.mkdir(parents=True, exist_ok=True)
    return p
