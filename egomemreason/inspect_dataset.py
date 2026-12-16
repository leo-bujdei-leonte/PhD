#!/usr/bin/env python
"""Browse the EgoMemReason questions next to the EgoLife frames they are asked about.

Usage example:
    python ./egomemreason/inspect_dataset.py
    python ./egomemreason/inspect_dataset.py --egolife D:/EgoLife
    python ./egomemreason/inspect_dataset.py --identity jake --type ordering
    python ./egomemreason/inspect_dataset.py --question 17 --frame-mode
    python ./egomemreason/inspect_dataset.py <run> --result unparsed

--ann is the benchmark's questions: annotations_public.jsonl from
https://huggingface.co/datasets/Ted412/EgoMemReason (`hf download Ted412/EgoMemReason
annotations_public.jsonl --repo-type dataset --local-dir <dir>`), or the folder
holding it (default: $EGOMEM_DATA, else ../EgoMemReason/data). 500 multiple-choice
questions, a json object per line:

    {"example_id": 1..500, "p_id": "A1_JAKE_DAY7_19_00_00_q001",
     "identity": <the EgoLife participant: A1_JAKE ... A6_SHURE>,
     "query_time": "DAY7, 19:00:00" (when the question is asked),
     "question", "options": {"A": ..., up to "J"},
     "query_type": <one of six: Cumulative State Tracking and Temporal Counting
                    (entity memory), Event Ordering and Event Linking (event
                    memory), Spatial Preference and Activity Pattern (behaviour
                    memory)>}

The answer key is private: the leaderboard Space scores submissions against it.
A json list of the same records, or records with "correct_answer" (the authors'
private split), work too; the correct answers are then shown and scored.

--egolife is where the frames are (default: $EGOLIFE_FRAMES_INDEX, else
../EgoLife). EgoMemReason does not redistribute them: they are EgoLife's week of
egocentric video per participant (https://egolife-ai.github.io/, lmms-lab/EgoLife
on Hugging Face). Looked for in this order:
  - a frames index, as the benchmark's eval scripts read it (data/README.md): the
    file, or a folder holding egolife_frames_index.json. {identity: [{"day":
    "DAY1", "time": "11094300" (HHMMSScc), "path": <jpg>}]}. Paths that do not
    exist here (e.g. /pvc/data/EgoLife/frames/...) are looked up under the
    index's folder, dropping leading folders until the first frame is found.
  - egolife_frames_index_per_identity/<identity>.json, the Qwen3VL scripts'
    index split by participant (or that folder itself)
  - frames/<identity>/DAY<d>/<clip>/<s>.jpg, the 1-fps pool that
    avp/k8s/scripts/egolife_frames.py extracts (or the frames folder itself)
  - the clips, <identity>/DAY<d>/DAY<d>_<identity>_<HHMMSSff>.mp4 (30 s each,
    named by their start time), read at one frame per second
Questions can be browsed without frames. For the last two, a participant's
frames are listed once and kept in <identity>/.inspect_dataset_cache.json, used
until a clip folder or clip in their DAY<d> folders is added, removed or changed.

The window first lists the question groups: the 500 questions are asked at 318
(participant, query time) pairs, and all of a group's questions are about the
same video, the participant's frames from the start of their week up to the
query time. The list can be filtered by participant and query type. Double-click
a group (or --question) to play that video next to its questions: the selected
question with its options (the correct one highlighted when the answer key is
known), and what the video covers. The timeline is split into the days of the
week; hours without recording (nights) are left out, so it runs frame by frame.

Generations: pass a model's answers to show them, joined to the questions on
their example_id. Either a run folder of avp/k8s (predictions.jsonl from
merge_egomem.py, else the shards' shard_*/part_*/results.jsonl or output.json),
or one file: those, submission.json, or the output of the benchmark's eval
scripts ({"results": [...]}, or a list of records). The leaderboard Space's
per-type and overall accuracy is shown from the score.json beside it
(score_egomem.py). Without the answer key a model's answers cannot be scored
here: the list shows how many have an option letter, and the filter can pick the
questions whose output had none (unparsed: merge_egomem.py submits those as A).
With the key (in --ann, or the records' correct_answer / is_correct), the list
shows accuracy and the filter picks right or wrong answers.

Frame mode (f, or --frame-mode) shows only the frames a model is given: every
frame up to the query time, then 256 of them evenly spaced from the first to
the last, `int(i * (n - 1) / 255)` for i < 256, as avp/k8s's
egomem_common.uniform samples them (all of them when there are fewer;
`np.linspace(0, n - 1, 256, dtype=int)` can pick one frame earlier, where its
float steps fall just short of a whole number). 256 is the paper's Table 1
setting for Qwen-3-VL-8B; change it with --frames (by default the most frames a
loaded run gave a model). The timeline marks them, seeks snap to the nearest
one, and the frame and skip controls move between them.

Controls (buttons, or keys)
---------------------------
    space            play / pause
    f                frame mode on / off
    <- / ->          back / forward 1 min of recording   (shift: 10 min, ctrl:
                     1 h); at least one sampled frame in frame mode
    , / .            one frame (a second) back / forward (pauses); a sampled
                     frame in frame mode
    Home / End       the first frame / the last one before the query time
    [ / ]            slower / faster (1 .. 1000 frames per second)
    p / n, up / dn   previous / next question; clicking a row does the same
    PgUp / PgDn      previous / next group of the list
    click timeline   seek
    Esc              back to the group list

Needs OpenCV (pip install opencv-python) and Tk (part of most Python installs).
"""

from __future__ import annotations

import argparse
import bisect
import collections
import contextlib
import hashlib
import json
import math
import os
import re
import sys
import time
import tkinter as tk
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import font as tkfont
from tkinter import ttk
from typing import Any, NamedTuple

GIT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_ANN = GIT_DIR / "EgoMemReason" / "data"
DEFAULT_EGOLIFE = GIT_DIR / "EgoLife"
ANN_NAME = "annotations_public.jsonl"
INDEX_NAME = "egolife_frames_index.json"
PER_IDENTITY_NAME = "egolife_frames_index_per_identity"

IDENTITIES = ("A1_JAKE", "A2_ALICE", "A3_TASHA", "A4_LUCIA", "A5_KATRINA", "A6_SHURE")
# The six query types, in the order of the paper's tables, and their memory type.
QUERY_TYPES = (
    "Cumulative State Tracking",
    "Temporal Counting",
    "Event Ordering",
    "Event Linking",
    "Spatial Preference",
    "Activity Pattern",
)
TYPE_LABELS = {  # the column names of the README's results table
    "Cumulative State Tracking": "Tracking",
    "Temporal Counting": "Counting",
    "Event Ordering": "Ordering",
    "Event Linking": "Linking",
    "Spatial Preference": "Spatial",
    "Activity Pattern": "Activity",
}
MEMORY_TYPES = {
    "Cumulative State Tracking": "entity",
    "Temporal Counting": "entity",
    "Event Ordering": "event",
    "Event Linking": "event",
    "Spatial Preference": "behaviour",
    "Activity Pattern": "behaviour",
}

DAY = 86400.0
CLIP_SECONDS = 30  # an EgoLife clip's length; clips are read at 1 frame per second
SPEEDS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)  # frames shown per second
DEFAULT_SPEED = 10
N_SAMPLED = 256  # frames per question in the paper's Table 1 (Qwen-3-VL-8B)


# --------------------------------------------------------------------------- #
# Times
# --------------------------------------------------------------------------- #
# Times are seconds since midnight before DAY0, so DAY<d> starts at d * DAY.
_QUERY_TIME = re.compile(
    r"\s*DAY\s*(\d+)\s*,?\s*(\d{1,2}):(\d{2}):(\d{2})\s*", re.IGNORECASE
)
_DAY = re.compile(r"\s*DAY\s*(\d+)\s*", re.IGNORECASE)
CLIP_RE = re.compile(r"^DAY(\d+)_(A\d+_[A-Z]+)_(\d{8})$")


def parse_query_time(s: str) -> float:
    """'DAY6, 13:11:38' -> its time in seconds."""
    m = _QUERY_TIME.fullmatch(s)
    if not m:
        raise ValueError(f"bad query_time {s!r}")
    d, hh, mm, ss = (int(g) for g in m.groups())
    return d * DAY + hh * 3600 + mm * 60 + ss


def hhmmsscc(v: int | str) -> float:
    """Seconds since midnight of a time written HHMMSScc (hundredths), e.g.
    11094208 -> 11:09:42.08, as the frames index and clip names have it."""
    v = int(v)
    return v // 1000000 * 3600 + v // 10000 % 100 * 60 + v // 100 % 100 + v % 100 / 100


def index_time(day: int | str, t: int | str) -> float:
    """A frames index entry's "day" ("DAY3") and "time" (HHMMSScc), in seconds."""
    if isinstance(day, str):
        m = _DAY.fullmatch(day)
        if not m:
            raise ValueError(f"bad day {day!r}")
        day = int(m.group(1))
    return int(day) * DAY + hhmmsscc(t)


def day_of(t: float) -> int:
    return int(t // DAY)


def fmt_time(t: float) -> str:
    """'DAY3 14:22:05' (seconds rounded down)."""
    s = int(t % DAY)
    return f"DAY{day_of(t)} {s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


def fmt_span(seconds: float) -> str:
    """A duration as '2 d 3 h', '25 h 13 min', '13 min 5 s' or '45 s'."""
    s = round(max(0.0, seconds))
    d, h, m = s // 86400, s // 3600 % 24, s // 60 % 60
    if d >= 2:
        return f"{d} d {h} h"
    if s >= 3600:
        return f"{s // 3600} h {m} min"
    if s >= 60:
        return f"{m} min {s % 60} s"
    return f"{s} s"


# --------------------------------------------------------------------------- #
# Questions
# --------------------------------------------------------------------------- #
def _letter(v: Any) -> str | None:
    """An answer letter from a field ("b", " B" -> "B"), None if empty."""
    if v is None:
        return None
    s = str(v).strip().upper()
    return s or None


def _options(raw: Any) -> dict[str, str]:
    """The options as {letter: text}: a dict (the HF file; a datasets struct
    has every letter, None for the missing ones), or a list of "A. ..." lines or
    {"id", "text"} objects."""
    out: dict[str, str] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            if v is not None:
                out[str(k).strip().upper()] = str(v)
    elif isinstance(raw, list):
        for i, o in enumerate(raw):
            if isinstance(o, dict) and o.get("id") is not None:
                out[str(o["id"]).strip().upper()] = str(o.get("text", ""))
            elif o is not None:
                m = re.match(r"\s*([A-Z])\s*[.)]\s*(.*)", str(o), re.DOTALL)
                letter = m.group(1) if m else chr(ord("A") + i)
                out[letter] = m.group(2).strip() if m else str(o)
    return out


@dataclass
class Question:
    id: int  # example_id
    pid: str
    identity: str
    query_time: str  # as the file has it
    t: float  # the query time in seconds (parse_query_time)
    qtype: str
    question: str
    options: dict[str, str]  # letter -> text, A to at most J
    answer: str | None = None  # the correct letter, if the file has the key
    pred: Prediction | None = None  # the model's answer, with a generation file

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Question:
        qid = int(d["example_id"])
        qt = str(d.get("query_time", ""))
        try:
            t = parse_query_time(qt)
        except ValueError as e:
            raise ValueError(f"question {qid}: {e}") from None
        return cls(
            id=qid,
            pid=str(d.get("p_id") or ""),
            identity=str(d.get("identity", "")),
            query_time=qt,
            t=t,
            qtype=str(d.get("query_type", "")),
            question=str(d.get("question", "")),
            options=_options(d.get("options")),
            answer=_letter(d.get("correct_answer") or d.get("answer")),
        )

    @property
    def memory(self) -> str:
        return MEMORY_TYPES.get(self.qtype, "")

    @property
    def group(self) -> str:
        return group_key(self.identity, self.t)


def group_key(identity: str, t: float) -> str:
    """The name of a (participant, query time) group, e.g. 'A1_JAKE DAY7 19:00:00'."""
    return f"{identity} {fmt_time(t)}"


def question_order(q: Question) -> tuple[int, int]:
    """Sort key: query type (in QUERY_TYPES order), then id."""
    i = QUERY_TYPES.index(q.qtype) if q.qtype in QUERY_TYPES else 99
    return i, q.id


def find_annotations(path: Path) -> Path:
    """The questions file at path, or in the folder path."""
    path = Path(path)
    if path.is_file():
        return path
    if path.is_dir():
        if (path / ANN_NAME).is_file():
            return path / ANN_NAME
        hits = sorted(path.glob("*.jsonl"))
        if len(hits) == 1:
            return hits[0]
    raise FileNotFoundError(
        f"EgoMemReason questions not found: {path}  (use --ann, see --help)"
    )


def read_json(path: Path) -> Any:
    """A json file, or a list of the objects of a .jsonl file (one per line)."""
    text = Path(path).read_text(encoding="utf-8")
    if path.suffix == ".jsonl" or not text.lstrip().startswith(("[", "{")):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def records_of(doc: Any, path: Path) -> list[dict[str, Any]]:
    """The records of a file read by read_json: a list, or a json object with a
    "results" list (the eval scripts' output)."""
    rows = doc.get("results") if isinstance(doc, dict) else doc
    if isinstance(rows, list):
        return [r for r in rows if isinstance(r, dict)]
    raise ValueError(f'{path} is neither a list of records nor has "results"')


def load_records(path: Path) -> list[dict[str, Any]]:
    return records_of(read_json(path), path)


# --------------------------------------------------------------------------- #
# Generations (a model's answers)
# --------------------------------------------------------------------------- #
RESULTS = ("right", "wrong", "unscored", "unparsed", "missing")  # filter choices
RAW_KEYS = ("raw_output", "raw_response", "synthesizer_raw", "response", "output")
RUN_FILES = ("predictions.jsonl", "results.jsonl", "output.json", "submission.json")


def record_id(r: dict[str, Any]) -> int | None:
    """A record's example_id (or id), None if it has none."""
    rid = r.get("example_id", r.get("id"))
    try:
        return None if rid is None else int(rid)
    except (TypeError, ValueError):
        return None


def parse_choice(raw: str | None, options: dict[str, str]) -> str | None:
    """The option letter in a model's output, as the benchmark's Qwen3-VL script
    reads it (evaluation/Qwen3VL/run_egolife_qwen3vl.py, also used by avp/k8s):
    the output itself, "answer: B"-style, a lone letter, then an option's text."""
    text = str(raw or "").strip()
    if not text:
        return None
    if text in options:
        return text
    pat = r"(?:option|answer|choice)\s*[:\-]?\s*\(?\s*([A-L])\s*\)?"
    for letter in re.findall(pat, text, flags=re.IGNORECASE) + re.findall(
        r"\b([A-L])\b", text, flags=re.IGNORECASE
    ):
        if letter.upper() in options:
            return letter.upper()
    junk = r"[\s\.\,\!\?\:\;\(\)\[\]\{\}\"']"
    normalized = re.sub(junk, "", text).lower()
    for key, value in options.items():
        v = re.sub(junk, "", value).lower()
        if v and v in normalized:
            return key
    return None


@dataclass
class Prediction:
    letter: str | None  # the option the model picked (None: no option letter)
    raw: str = ""  # the model's output, if the file has it
    correct: bool | None = None  # None: no answer key
    submitted: str | None = None  # what went to the leaderboard, if not letter
    answer: str | None = None  # the correct letter, as the generation file has it
    details: list[str] = field(default_factory=list)  # frames, rounds, time
    error: str = ""

    @property
    def verdict(self) -> str:
        """ "right" / "wrong" with an answer key; else "unscored", or "unparsed"
        when the output had no option letter."""
        if self.correct is not None:
            return "right" if self.correct else "wrong"
        return "unscored" if self.letter else "unparsed"

    @property
    def score(self) -> float | None:
        return None if self.correct is None else float(self.correct)


def _details(r: dict[str, Any]) -> list[str]:
    out = []
    frames = r.get("num_frames", r.get("n_input_frames"))
    if frames is not None:
        out.append(f"{frames} frames")
    if r.get("rounds_used") is not None:
        out.append(f"{r['rounds_used']} rounds")
    if r.get("frames_used_total") is not None:
        out.append(f"{r['frames_used_total']} frames in all")
    if r.get("prompt_tokens") is not None:
        out.append(f"{r['prompt_tokens']} prompt tokens")
    secs = r.get("total_s", r.get("response_time_sec", r.get("latency_s")))
    if isinstance(secs, (int, float)):
        out.append(f"{secs:.1f} s")
    if r.get("finish_reason") not in (None, "stop"):
        out.append(f"finish: {r['finish_reason']}")
    return out


def find_generations(path: Path) -> tuple[list[Path], Path]:
    """The files holding a run's answers, and the folder they describe.

    A file is itself; a run folder gives predictions.jsonl (merge_egomem.py),
    else its shards' results.jsonl / output.json, else submission.json, else its
    only json file with records.
    """
    path = Path(path)
    if path.is_file():
        return [path], path.parent
    if not path.is_dir():
        raise FileNotFoundError(f"Generation file not found: {path}")
    if (path / "predictions.jsonl").is_file():
        return [path / "predictions.jsonl"], path
    shards = sorted(path.glob("shard_*/part_*/results.jsonl"))
    shards += sorted(path.glob("shard_*/part_*/output.json"))
    if shards:
        return shards, path
    if (path / "submission.json").is_file():
        return [path / "submission.json"], path
    skip = {"score.json", "summary.json"}
    hits = [p for p in sorted(path.glob("*.json*")) if p.name not in skip]
    if len(hits) == 1:
        return hits, path
    if not hits:
        raise FileNotFoundError(f"No predictions or results under {path}")
    listed = "\n  ".join(str(h) for h in hits)
    raise ValueError(f"Several generation files under {path}, pick one:\n  {listed}")


def load_space_scores(path: Path) -> dict[str, float]:
    """The leaderboard Space's accuracy (%) per query type and "Overall", from
    the score.json score_egomem.py writes ({"scores": {name: percent}})."""
    if not path.is_file():
        return {}
    d = json.loads(path.read_text(encoding="utf-8"))
    scores = d.get("scores") if isinstance(d, dict) else None
    out: dict[str, float] = {}
    for name, v in (scores or {}).items():
        n = str(name).strip().lower()
        if not isinstance(v, (int, float)):
            continue
        for t in QUERY_TYPES:
            if n == t.lower():
                out[t] = float(v)
        if n.startswith("overall"):
            out["Overall"] = float(v)
    return out


class Generations:
    """A model's answers by example_id, from a run folder or a file (see
    find_generations). Shard files are read in order; a question answered in
    several keeps its last answer without an error."""

    def __init__(self, path: Path) -> None:
        self.files, self.folder = find_generations(path)
        self.records: list[dict[str, Any]] = []
        by_id: dict[int, dict[str, Any]] = {}
        model = ""
        for f in self.files:
            doc = read_json(f)
            if isinstance(doc, dict) and not model:
                model = str(doc.get("model") or doc.get("model_name") or "")
            for r in records_of(doc, f):
                i = record_id(r)
                if i is None:
                    self.records.append(r)  # joined on the question text
                elif not r.get("error") or i not in by_id:
                    by_id[i] = r
        self.records += by_id.values()
        self.path = self.files[0] if len(self.files) == 1 else self.folder
        generic = Path(self.path).name in RUN_FILES or len(self.files) > 1
        self.model = model or (self.folder.name if generic else Path(self.path).stem)
        self.space = load_space_scores(self.folder / "score.json")
        self.unmatched = 0  # records of no question, after Dataset.attach

    def describe(self) -> str:
        if len(self.files) == 1:
            return str(self.files[0])
        return f"{self.folder}  ({len(self.files)} shard files)"

    def frame_count(self) -> int | None:
        """The most frames a record says the model was given, if any says so."""
        counts = [r.get("num_frames", r.get("n_input_frames")) for r in self.records]
        ints = [int(c) for c in counts if isinstance(c, (int, float)) and c > 0]
        return max(ints) if ints else None

    @staticmethod
    def prediction(q: Question, r: dict[str, Any]) -> Prediction:
        raw = next((str(r[k]) for k in RAW_KEYS if r.get(k)), "")
        if "pred" in r or "predicted_answer" in r:
            p = r.get("pred", r.get("predicted_answer"))
            letter = _letter(p)
            if letter not in q.options:
                letter = None
                if p and not raw:
                    raw = str(p)  # the Qwen3VL script keeps an unparsed output
        else:
            letter = parse_choice(raw, q.options)
        submitted = _letter(r.get("submitted"))
        answer = _letter(r.get("correct_answer") or r.get("answer"))
        key = q.answer or answer
        if key:
            correct: bool | None = letter == key
        else:
            flag = r.get("is_correct", r.get("correct"))
            correct = flag if isinstance(flag, bool) else None
        return Prediction(
            letter=letter,
            raw=raw,
            correct=correct,
            submitted=submitted if submitted != letter else None,
            answer=answer,
            details=_details(r),
            error=str(r.get("error") or ""),
        )


def accuracy(qs: Iterable[Question]) -> float | None:
    """Mean score over the questions with a scored answer (0..1)."""
    scores = [q.pred.score for q in qs if q.pred and q.pred.score is not None]
    return sum(scores) / len(scores) if scores else None


@dataclass(frozen=True)
class Filter:
    identity: str | None = None
    qtype: str | None = None
    result: str | None = None  # a Prediction.verdict, or "missing"

    def keep(self, q: Question) -> bool:
        if self.identity and q.identity != self.identity:
            return False
        if self.qtype and q.qtype != self.qtype:
            return False
        if self.result:
            return (q.pred.verdict if q.pred else "missing") == self.result
        return True

    def describe(self) -> str:
        parts = [p for p in (self.identity, self.qtype) if p]
        if self.result:
            parts.append(f"model {self.result}")
        return ", ".join(parts)


# --------------------------------------------------------------------------- #
# Frames
# --------------------------------------------------------------------------- #
class Frame(NamedTuple):
    t: float  # when it was recorded, in seconds (DAY<d> starts at d * DAY)
    path: str  # a JPEG, or the clip it is read from
    offset: float | None = None  # seconds into the clip; None for a JPEG


def _path_remapper(path: str, bases: list[Path]) -> Callable[[str], str] | None:
    """A function moving index paths under one of bases, if path is missing here
    but a tail of it (after dropping leading folders) is under that base."""
    if os.path.exists(path):
        return None
    starts = [m.start() for m in re.finditer(r"[^\\/]+", path)]
    for base in bases:
        for s in starts[1:]:
            if (base / path[s:]).exists():
                prefix, new = path[:s], str(base) + os.sep
                return lambda p: new + p[len(prefix) :] if p.startswith(prefix) else p
    return None


def index_frames(entries: Iterable[Any], bases: list[Path]) -> list[Frame]:
    """Frames index entries ({"day", "time", "path"}) as frames in time order,
    their paths moved under one of bases if they are not found as they are."""
    out = []
    for e in entries:
        try:
            out.append(Frame(index_time(e["day"], e["time"]), str(e["path"])))
        except (KeyError, TypeError, ValueError):
            continue
    out.sort(key=lambda f: f.t)
    remap = _path_remapper(out[0].path, bases) if out else None
    if remap is not None:
        out = [Frame(f.t, remap(f.path)) for f in out]
    return out


def clip_start(name: str) -> float | None:
    """A clip's start time from its name (DAY1_A1_JAKE_11094208), None if not one."""
    m = CLIP_RE.match(name)
    return int(m.group(1)) * DAY + hhmmsscc(m.group(3)) if m else None


def tree_frames(base: Path) -> list[Frame]:
    """A participant's frames under base: the 1-fps pool's clip folders
    (DAY<d>/<clip>/<s>.jpg, with egolife_frames.py's frames.json giving each
    frame's time in the clip) and the clips themselves (DAY<d>/<clip>.mp4, a
    frame per second)."""
    out: list[Frame] = []
    for day_dir in sorted(base.glob("DAY*")):
        if not day_dir.is_dir():
            continue
        for p in sorted(day_dir.iterdir()):
            start = clip_start(p.stem if p.suffix == ".mp4" else p.name)
            if start is None:
                continue
            if p.suffix == ".mp4" and p.is_file():
                out += [Frame(start + k, str(p), float(k)) for k in range(CLIP_SECONDS)]
            elif p.is_dir():
                out += _pool_clip(p, start)
    out.sort(key=lambda f: f.t)
    return out


def _pool_clip(clip_dir: Path, start: float) -> list[Frame]:
    """A pool clip folder's frames: frames.json lists [second, time in the clip]
    pairs; without it, <s>.jpg is taken as second s."""
    try:
        manifest = json.loads((clip_dir / "frames.json").read_text())
        pairs = [(int(k), float(t)) for k, t in manifest]
    except (OSError, ValueError, TypeError):
        stems = [p.stem for p in clip_dir.glob("*.jpg")]
        pairs = [(int(s), float(s)) for s in stems if s.isdigit()]
    return [Frame(start + t, str(clip_dir / f"{k:02d}.jpg")) for k, t in pairs]


CACHE_NAME = ".inspect_dataset_cache.json"
CACHE_VERSION = 1


def tree_signature(base: Path) -> str:
    """What a cached listing of base is valid for: the name, size and modification
    time of every entry of its DAY<d> folders. Adding, removing or renaming a clip
    folder or clip changes it, and so does adding, removing or replacing a file in
    a clip folder (its folder's time changes).

    Each entry is stat'ed itself (0.3 s for A3_TASHA's 4,844 clip folders): the
    times a folder listing gives are NTFS's copies in the parent folder, which
    lag behind a subfolder's own until it is next opened.
    """
    h = hashlib.sha1()
    for day_dir in sorted(base.glob("DAY*")):
        if not day_dir.is_dir():
            continue
        with os.scandir(day_dir) as it:
            entries = sorted(it, key=lambda e: e.name)
        for e in entries:
            st = os.stat(e.path)
            line = f"{day_dir.name}/{e.name}\t{st.st_size}\t{st.st_mtime_ns}\n"
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def cached_tree_frames(base: Path) -> list[Frame]:
    """tree_frames(base), kept in base/CACHE_NAME for next time.

    Listing a participant's 1-fps pool reads a frames.json per clip folder
    (4,844 for A3_TASHA): 6 to 21 s on Windows, where the cache takes well under
    a second. The cache is used while tree_signature(base) is unchanged; where it
    cannot be written (a read-only copy), the frames are listed every time.
    """
    if not base.is_dir():
        return []
    sig = tree_signature(base)
    cache = base / CACHE_NAME
    prefix = str(base) + os.sep
    try:
        d = json.loads(cache.read_text(encoding="utf-8"))
        if d["version"] == CACHE_VERSION and d["signature"] == sig:
            return [
                Frame(t, prefix + rel.replace("/", os.sep), off)
                for t, rel, off in d["frames"]
            ]
    except (OSError, ValueError, KeyError, TypeError):
        pass  # no cache, an old one or a broken one: list the frames
    frames = tree_frames(base)
    if frames and all(f.path.startswith(prefix) for f in frames):
        rows = [
            [f.t, f.path[len(prefix) :].replace(os.sep, "/"), f.offset] for f in frames
        ]
        doc = {"version": CACHE_VERSION, "signature": sig, "frames": rows}
        tmp = cache.with_name(cache.name + ".tmp")
        try:
            tmp.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, cache)
        except OSError:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
    return frames


class FrameSource:
    """Where the EgoLife frames are (see --egolife), and each participant's
    frames in time order (read on first use)."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.kind, self.where = self._detect(path)
        self._index: dict[str, Any] | None = None
        self._frames: dict[str, list[Frame]] = {}
        self._times: dict[str, list[float]] = {}

    @staticmethod
    def _detect(path: Path | None) -> tuple[str, Path | None]:
        if path is None or not path.exists():
            return "", None
        if path.is_file():
            return ("index", path) if path.suffix == ".json" else ("", None)
        if (path / INDEX_NAME).is_file():
            return "index", path / INDEX_NAME
        if (path / PER_IDENTITY_NAME).is_dir():
            return "per-identity", path / PER_IDENTITY_NAME
        if any((path / f"{i}.json").is_file() for i in IDENTITIES):
            return "per-identity", path
        frames = path / "frames"
        if any((frames / i).is_dir() for i in IDENTITIES):
            return "tree", frames
        if any((path / i).is_dir() for i in IDENTITIES):
            return "tree", path
        return "", None

    @property
    def found(self) -> bool:
        return bool(self.kind)

    def describe(self) -> str:
        if not self.kind:
            return f"no EgoLife frames found at {self.path} (see --egolife)"
        what = {
            "index": "frames index",
            "per-identity": "per-participant frames index",
            "tree": "frames and clips under",
        }[self.kind]
        return f"{what} {self.where}"

    def _entries(self, identity: str) -> list[Any]:
        assert self.where is not None
        if self.kind == "index":
            if self._index is None:
                d = json.loads(self.where.read_text(encoding="utf-8"))
                if not isinstance(d, dict):
                    raise ValueError(f"{self.where} is not a dict keyed by identity")
                self._index = d
            return self._index.pop(identity, None) or []  # kept as frames from now
        p = self.where / f"{identity}.json"
        if not p.is_file():
            return []
        d = json.loads(p.read_text(encoding="utf-8"))
        return (d.get(identity) or []) if isinstance(d, dict) else d

    def frames(self, identity: str) -> list[Frame]:
        """identity's frames in time order ([] if none are found)."""
        if identity not in self._frames:
            if not self.kind:
                frames: list[Frame] = []
            elif self.kind == "tree":
                assert self.where is not None
                frames = cached_tree_frames(self.where / identity)
            else:
                assert self.where is not None
                bases = [self.where.parent]
                if self.where.is_dir():
                    bases.append(self.where)
                frames = index_frames(self._entries(identity), bases)
            self._frames[identity] = frames
            self._times[identity] = [f.t for f in frames]
        return self._frames[identity]

    def times(self, identity: str) -> list[float]:
        self.frames(identity)
        return self._times[identity]

    def before(self, identity: str, t: float) -> int:
        """How many of identity's frames are at or before t (the query time)."""
        return bisect.bisect_right(self.times(identity), t)


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class Dataset:
    def __init__(self, ann: Path, frames: FrameSource | None = None) -> None:
        self.path = find_annotations(ann)
        try:
            qs = [Question.from_json(d) for d in load_records(self.path)]
        except (KeyError, TypeError) as e:
            raise ValueError(f"{self.path}: a question without {e}") from None
        self.questions = sorted(qs, key=question_order)
        if not self.questions:
            raise ValueError(f"No questions in {self.path}")
        self.by_id = {q.id: q for q in self.questions}
        self.groups: dict[str, list[Question]] = {}
        for q in sorted(self.questions, key=lambda q: (q.identity, q.t)):
            self.groups.setdefault(q.group, [])
        for q in self.questions:
            self.groups[q.group].append(q)
        self.has_key = any(q.answer for q in self.questions)
        self.frames = frames or FrameSource(None)
        self.gen: Generations | None = None

    def attach(self, gen: Generations) -> None:
        """Give each question its answer in gen (joined on example_id, else on
        the participant and question text)."""
        self.gen = gen
        by_text = {
            (q.identity, " ".join(q.question.split())): q for q in self.questions
        }
        found: dict[int, dict[str, Any]] = {}
        gen.unmatched = 0
        for r in gen.records:
            rid = record_id(r)
            q = None if rid is None else self.by_id.get(rid)
            if q is None:
                who = str(r.get("identity") or r.get("video_id") or "")
                q = by_text.get((who, " ".join(str(r.get("question", "")).split())))
            if q is None:
                gen.unmatched += 1
            else:
                found[q.id] = r
        for q in self.questions:
            rec = found.get(q.id)
            q.pred = None if rec is None else gen.prediction(q, rec)

    def group_questions(self, key: str, flt: Filter | None = None) -> list[Question]:
        return [q for q in self.groups.get(key, []) if flt is None or flt.keep(q)]

    def type_counts(self) -> collections.Counter[str]:
        return collections.Counter(q.qtype for q in self.questions)

    def identities(self) -> list[str]:
        found = {q.identity for q in self.questions}
        return [i for i in IDENTITIES if i in found] + sorted(found - set(IDENTITIES))

    def resolve_question(self, s: str) -> Question:
        """A question by its example_id or p_id."""
        s = s.strip()
        if s.isdigit() and int(s) in self.by_id:
            return self.by_id[int(s)]
        hits = [q for q in self.questions if q.pid and q.pid == s]
        if len(hits) == 1:
            return hits[0]
        raise ValueError(f"No question with example_id or p_id '{s}'")


# --------------------------------------------------------------------------- #
# Text shown in the GUI (pure functions, so they can be tested)
# --------------------------------------------------------------------------- #
@dataclass
class GroupRow:
    key: str
    identity: str
    t: float
    questions: list[Question]

    @property
    def n_questions(self) -> int:
        return len(self.questions)

    def types_text(self) -> str:
        """The group's query types, e.g. 'Ordering, Linking ×2'."""
        counts = collections.Counter(q.qtype for q in self.questions)
        parts = []
        for t, n in sorted(
            counts.items(),
            key=lambda kv: QUERY_TYPES.index(kv[0]) if kv[0] in QUERY_TYPES else 99,
        ):
            label = TYPE_LABELS.get(t, t)
            parts.append(f"{label} ×{n}" if n > 1 else label)
        return ", ".join(parts)

    def model_text(self) -> str:
        """Accuracy with an answer key, else how many answers have an option letter."""
        qs = self.questions
        acc = accuracy(qs)
        if acc is not None:
            return pct(acc, 0)
        answered = sum(bool(q.pred and q.pred.letter) for q in qs)
        return f"{answered}/{len(qs)}"


def group_rows(ds: Dataset, flt: Filter) -> list[GroupRow]:
    """One row per group with at least one question passing the filter."""
    rows = []
    for key, qs in ds.groups.items():
        kept = [q for q in qs if flt.keep(q)]
        if kept:
            rows.append(GroupRow(key, kept[0].identity, kept[0].t, kept))
    return rows


def pct(score: float | None, digits: int = 1) -> str:
    """A 0..1 score as a percentage ("-" for none), e.g. "35.7"."""
    return "-" if score is None else f"{100 * score:.{digits}f}"


def meta_text(q: Question) -> str:
    memory = f" ({q.memory} memory)" if q.memory else ""
    text = f"id {q.id}  |  {q.qtype}{memory}  |  asked {q.query_time}"
    return text + (f"  |  {q.pid}" if q.pid else "")


VERDICT_TAGS = {
    "right": "model_ok",
    "wrong": "model_bad",
    "unscored": "model_plain",
    "unparsed": "model_none",
}


def model_cell(q: Question) -> tuple[str, str]:
    """(model column text, row tag) for the question list."""
    p = q.pred
    if p is None:
        return "-", "none"
    text = p.letter or "?"
    if p.submitted:
        text += f" → {p.submitted}"
    tag = {"right": "ok", "wrong": "bad", "unparsed": "none"}.get(p.verdict, "")
    return text + {"ok": " ✓", "bad": " ✗"}.get(tag, ""), tag


def _model_lines(q: Question, p: Prediction, max_raw: int) -> list[tuple[str, str]]:
    if p.letter is None:
        text = "Model gave no option letter"
        if p.submitted:
            text += f" (submitted as {p.submitted})"
    else:
        text = f"Model answered {p.letter}"
    key = q.answer or p.answer
    if p.verdict == "right":
        text += ": correct"
    elif p.verdict == "wrong":
        text += f": wrong (correct: {key})" if key else ": wrong"
    elif p.verdict == "unscored":
        text += " (the answer key is private)"
    out = [("\n", ""), (text + "\n", VERDICT_TAGS[p.verdict])]
    raw = " ".join(p.raw.split())
    if raw and raw != p.letter:
        if len(raw) > max_raw:
            raw = raw[: max_raw - 3] + "..."
        out.append((f"raw output: {raw}\n", "raw"))
    if p.details:
        out.append(("  ·  ".join(p.details) + "\n", "raw"))
    if p.error:
        out.append((f"error: {p.error}\n", "warn"))
    if q.answer and p.answer and p.answer != q.answer:
        note = (
            f"note: the answer is {p.answer} in the generation file "
            f"but {q.answer} in the questions\n"
        )
        out.append((note, "warn"))
    return out


def question_lines(
    q: Question, with_model: bool = False, max_raw: int = 400
) -> list[tuple[str, str]]:
    """The question panel as (text, tag) segments; tags pick colours in the GUI.

    Options are tagged "correct" (the answer, when known), "wrong" (a wrong
    model pick), "picked" (the model's pick, unscored) or "option". The model's
    answer follows if the question has one, or if with_model (a generation file
    is loaded) a note that it has none.
    """
    out = [(q.question.strip() + "\n", "question")]
    p = q.pred
    key = q.answer or (p.answer if p else None)
    picked = p.letter if p else None
    for letter, text in q.options.items():
        marks = []
        if letter == key:
            marks.append("correct")
        if letter == picked:
            marks.append("model")
        if "correct" in marks:
            sym, tag = "✓", "correct"
        elif marks and key:
            sym, tag = "✗", "wrong"
        elif marks:
            sym, tag = "▸", "picked"
        else:
            sym, tag = "", "option"
        suffix = f"   ← {' + '.join(marks)}" if marks else ""
        out.append((f"{sym}\t{letter}. {text}{suffix}\n", tag))
    if key and key not in q.options:
        out.append((f"note: the answer {key!r} is not an option\n", "warn"))
    if p is not None:
        out += _model_lines(q, p, max_raw)
    elif with_model:
        out += [("\n", ""), ("Model: no answer for this question\n", "model_none")]
    return out


def video_lines(
    times: list[float], t_query: float, n_sampled: int
) -> list[tuple[str, str]]:
    """What the group's video covers: the frames up to the query time."""
    out = [("Video\n", "section")]
    if not times:
        return out + [("no frames before the query time\n", "scene")]
    n, first, last = len(times), times[0], times[-1]
    days = sorted({day_of(t) for t in times})
    text = (
        f"{n:,} frames, {fmt_time(first)} to {fmt_time(last)} "
        f"(DAY{days[0]}–DAY{days[-1]}, {fmt_span(n)} of recording at 1 fps)\n"
    )
    out.append((text, "scene"))
    if t_query - last > 60:
        out.append(
            (
                f"the last frame is {fmt_span(t_query - last)} before the query\n",
                "scene",
            )
        )
    k = min(n, n_sampled)
    gap = (n - 1) / (k - 1) if k > 1 else 0
    every = f", one every {fmt_span(gap)} of recording" if k < n else " (all of them)"
    out.append((f"a model given {n_sampled} frames sees {k}{every}\n", "scene"))
    return out


# --------------------------------------------------------------------------- #
# Playback logic (no GUI, no decoding)
# --------------------------------------------------------------------------- #
def sample_frames(n_frames: int, k: int = N_SAMPLED) -> list[int]:
    """The k frames a model is given out of the n_frames up to the query time.

    As avp/k8s's egomem_common.uniform: all of them if there are at most k,
    else int(i * (n - 1) / (k - 1)) for i < k, evenly spaced from the first frame
    to the last. Integer division here gives the same floor as that float
    division (i * (n - 1) is exact, and a non-whole quotient is at least
    1 / (k - 1) from a whole number); np.linspace(0, n - 1, k, dtype=int) is
    sometimes one lower (90,001 frames, k = 1024, i = 341: 29999, not 30000).
    """
    if n_frames <= k:
        return list(range(n_frames))
    if k <= 1:
        return [0]
    return [i * (n_frames - 1) // (k - 1) for i in range(k)]


class Playback:
    """Playback position (an index into the frames' times), pause state and speed.

    Frames are 1 s of recording apart, except across the breaks between
    recordings. Skips go by recording time. In frame mode only the frames in
    `sample` (what a model gets) are shown: seeks snap to the nearest of them,
    steps and playback go from one to the next.
    """

    def __init__(self, times: list[float], n_sampled: int = N_SAMPLED) -> None:
        if not times:
            raise ValueError("no frames to play")
        self.times = times
        self.n_frames = len(times)
        self.n_sampled = max(1, n_sampled)
        self.sample = sample_frames(self.n_frames, self.n_sampled)
        self.frame_mode = False
        self.si = 0  # index in sample of the frame shown, in frame mode
        self.frame = 0
        self.paused = True
        self.speed_i = SPEEDS.index(DEFAULT_SPEED)

    @property
    def t(self) -> float:
        return self.times[self.frame]

    @property
    def speed(self) -> int:
        return SPEEDS[self.speed_i]

    @property
    def rate(self) -> float:
        """Frames shown per second while playing."""
        return float(self.speed)

    @property
    def at_end(self) -> bool:
        if self.frame_mode:
            return self.si >= len(self.sample) - 1
        return self.frame >= self.n_frames - 1

    def nearest_sample(self, frame: int) -> int:
        """Index in sample of the sampled frame closest to frame (earlier on ties)."""
        i = bisect.bisect_left(self.sample, frame)
        near = [j for j in (i - 1, i) if 0 <= j < len(self.sample)]
        return min(near, key=lambda j: abs(self.sample[j] - frame))

    def _to_sample(self, i: int) -> None:
        self.si = min(max(i, 0), len(self.sample) - 1)
        self.frame = self.sample[self.si]

    def set_frame_mode(self, on: bool) -> None:
        self.frame_mode = on
        if on:
            self._to_sample(self.nearest_sample(self.frame))

    def seek(self, frame: int) -> None:
        frame = min(max(int(frame), 0), self.n_frames - 1)
        if self.frame_mode:
            self._to_sample(self.nearest_sample(frame))
        else:
            self.frame = frame

    def frame_at(self, seconds: float) -> int:
        """The frame seconds of recording time away from this one: the first at or
        after that time going forward, the last at or before it going back, so a
        skip crosses a break in the recording instead of stopping at it."""
        target = self.t + seconds
        if seconds >= 0:
            i = bisect.bisect_left(self.times, target)
        else:
            i = bisect.bisect_right(self.times, target) - 1
        if i == self.frame and seconds:  # always move at least one frame
            i += 1 if seconds > 0 else -1
        return min(max(i, 0), self.n_frames - 1)

    def skip(self, seconds: float) -> None:
        target = self.frame_at(seconds)
        if not self.frame_mode:
            self.seek(target)
            return
        i = self.nearest_sample(target)
        if i == self.si and seconds:  # always move at least one sampled frame
            i += 1 if seconds > 0 else -1
        self._to_sample(i)

    def step(self, n: int) -> None:
        """Move n frames, or n sampled frames in frame mode (back if n < 0); pause."""
        self.paused = True
        if self.frame_mode:
            self._to_sample(self.si + n)
        else:
            self.seek(self.frame + n)

    def to_end(self) -> None:
        self.seek(self.n_frames - 1)

    def play_pause(self) -> None:
        if self.paused and self.at_end:
            self.seek(0)  # at the end: play again from the start
        self.paused = not self.paused

    def advance(self, n: int = 1) -> int:
        """Play forward up to n (sampled) frames, pausing at the end."""
        if self.paused or n < 1:
            return self.frame
        if self.frame_mode:
            self._to_sample(self.si + n)
        else:
            self.seek(self.frame + n)
        if self.at_end:
            self.paused = True
        return self.frame

    def faster(self) -> None:
        self.speed_i = min(self.speed_i + 1, len(SPEEDS) - 1)

    def slower(self) -> None:
        self.speed_i = max(self.speed_i - 1, 0)


def position_text(pb: Playback, t_query: float) -> str:
    """Where playback is: time, frame and how long before the query time."""
    where = f"{fmt_time(pb.t)}   ({fmt_span(t_query - pb.t)} before the query)"
    frame = f"frame {pb.frame + 1:,}/{pb.n_frames:,}"
    if pb.frame_mode:
        return f"sampled frame {pb.si + 1}/{len(pb.sample)}   {where}   {frame}"
    return f"{where}   {frame}"


# --------------------------------------------------------------------------- #
# Decoding (as in vsi-bench/inspect_vsibench.py)
# --------------------------------------------------------------------------- #
class VideoReader:
    """Random access to frames, decoding forward instead of seeking for short hops."""

    GRAB_LIMIT = 50  # frames; HEVC seeks cost more than decoding this many

    def __init__(self, path: Path) -> None:
        import cv2  # lazy, so the logic above is usable without OpenCV

        self._cv2 = cv2
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video {path}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and math.isfinite(fps) and fps > 0 else 20.0
        self.pos = -1  # index of self.frame
        self.frame: Any = None  # last decoded BGR frame
        self._next: int | None = 0  # index the next cap.read() returns

    def read(self, idx: int) -> Any:
        """Frame idx as a BGR array, or None if it can't be decoded."""
        if idx == self.pos and self.frame is not None:
            return self.frame
        nxt = self._next
        if nxt is None or not nxt <= idx <= nxt + self.GRAB_LIMIT:
            self.cap.set(self._cv2.CAP_PROP_POS_FRAMES, idx)
            nxt = idx
        for _ in range(idx - nxt):
            if not self.cap.grab():
                self._next = None
                return None
        ok, frame = self.cap.read()
        if not ok:
            self._next = None
            return None
        self.pos, self.frame, self._next = idx, frame, idx + 1
        return frame

    def close(self) -> None:
        self.cap.release()


def read_image(path: str) -> Any:
    """A JPEG as a BGR array, or None (np.fromfile: cv2.imread fails on
    non-ASCII paths on Windows)."""
    import cv2
    import numpy as np

    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


class FrameReader:
    """Frames as BGR arrays: JPEGs, or a second of a clip (kept open)."""

    def __init__(self) -> None:
        self._video: VideoReader | None = None
        self._video_path = ""
        self._last: tuple[Frame, Any] | None = None

    def read(self, f: Frame) -> Any:
        if self._last is not None and self._last[0] == f:
            return self._last[1]
        img: Any = None
        if f.offset is None:
            img = read_image(f.path)
        else:
            if f.path != self._video_path:
                self.close()
                self._video_path = f.path
                try:
                    self._video = VideoReader(Path(f.path))
                except RuntimeError:
                    self._video = None
            if self._video is not None:
                img = self._video.read(round(f.offset * self._video.fps))
        self._last = (f, img)
        return img

    def close(self) -> None:
        if self._video is not None:
            self._video.close()
        self._video, self._video_path, self._last = None, "", None


def frame_to_photo(
    frame: Any, width: int, height: int, master: tk.Misc
) -> tk.PhotoImage:
    """Scale a BGR frame to fit width x height (keeping its aspect) as a Tk image."""
    import cv2

    h, w = frame.shape[:2]
    s = min(width / w, height / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    rgb = cv2.cvtColor(
        cv2.resize(frame, (nw, nh), interpolation=interp), cv2.COLOR_BGR2RGB
    )
    ppm = b"P6 %d %d 255 " % (nw, nh) + rgb.tobytes()
    return tk.PhotoImage(master=master, data=ppm, format="PPM")


# --------------------------------------------------------------------------- #
# GUI
# --------------------------------------------------------------------------- #
GREEN, RED, AMBER, GREY, BLUE = "#1a7f37", "#cf222e", "#9a6700", "#8c959f", "#0969da"
ALL = "all"


class App:
    """Tk front end: a group list, and a player with the question panel."""

    SKIP_S = 60.0
    BIG_SKIP_S = 600.0
    HUGE_SKIP_S = 3600.0
    PANEL_W = 520
    POLL_MS = 40  # timer period while paused

    def __init__(
        self,
        root: tk.Tk | tk.Toplevel,
        ds: Dataset,
        flt: Filter | None = None,
        frame_mode: bool = False,
        n_sampled: int = N_SAMPLED,
    ) -> None:
        self.root, self.ds = root, ds
        self.flt = flt or Filter()
        self.frame_mode = frame_mode  # kept from group to group
        self.n_sampled = n_sampled
        self.rows: list[GroupRow] = []
        self.group: str | None = None  # the open group, while the player shows
        self.t_query = 0.0  # its query time
        self.questions: list[Question] = []  # its questions passing the filter
        self.q_index: int | None = None  # the question in the panel
        self.frames: list[Frame] = []  # its frames up to the query time
        self.pb: Playback | None = None  # None: no frames for the open group
        self.reader = FrameReader()
        self.video_msg = ""  # why there are no frames
        self.player: ttk.Frame | None = None
        self._photo: tk.PhotoImage | None = None
        self._after: str | None = None
        self._acc = 0.0  # frames owed to the wall clock while playing
        self._last = 0.0
        self._seek_to: int | None = None
        self._tl_x = (0, 1)  # timeline bar x range, set when it is drawn

        self._set_title()
        w = min(1500, root.winfo_screenwidth() - 60)
        h = min(900, root.winfo_screenheight() - 100)
        root.geometry(f"{w}x{h}")
        root.minsize(1000, 640)
        self._init_style()
        self.picker = self._build_picker()
        self.picker.pack(fill="both", expand=True)
        self._bind_keys()
        self.set_filter(self.flt)
        self.picker_tree.focus_set()

    # ---- setup ------------------------------------------------------------ #
    def _set_title(self, group: str | None = None) -> None:
        parts = ["EgoMemReason"]
        if self.ds.gen is not None:
            parts.append(self.ds.gen.model)
        if group is not None:
            parts.append(group)
        self.root.title(" | ".join(parts))

    def _init_style(self) -> None:
        fam = tkfont.nametofont("TkDefaultFont").actual("family")
        self.f_title = (fam, 13, "bold")
        self.f_header = (fam, 12, "bold")
        self.f_body = (fam, 11)
        self.f_bold = (fam, 11, "bold")
        self.f_small = (fam, 9)
        style = ttk.Style(self.root)
        style.configure("Title.TLabel", font=self.f_title)
        style.configure("Header.TLabel", font=self.f_header)
        style.configure("Small.TLabel", font=self.f_small, foreground="#57606a")

    def _bind_keys(self) -> None:
        self.keys: dict[str, Callable[[], None]] = {
            "<space>": self.play_pause,
            "<Left>": lambda: self.skip(-self.SKIP_S),
            "<Right>": lambda: self.skip(self.SKIP_S),
            "<Shift-Left>": lambda: self.skip(-self.BIG_SKIP_S),
            "<Shift-Right>": lambda: self.skip(self.BIG_SKIP_S),
            "<Control-Left>": lambda: self.skip(-self.HUGE_SKIP_S),
            "<Control-Right>": lambda: self.skip(self.HUGE_SKIP_S),
            "<comma>": lambda: self.step_frames(-1),
            "<period>": lambda: self.step_frames(1),
            "<Home>": self.restart,
            "<End>": self.to_end,
            "<bracketleft>": self.slower,
            "<bracketright>": self.faster,
            "<KeyPress-p>": lambda: self.browse(-1),
            "<KeyPress-n>": lambda: self.browse(1),
            "<Up>": lambda: self.browse(-1),
            "<Down>": lambda: self.browse(1),
            "<Prior>": lambda: self.next_group(-1),
            "<Next>": lambda: self.next_group(1),
            "<KeyPress-f>": self.toggle_frame_mode,
            "<Escape>": self.close_group,
        }
        for seq, fn in self.keys.items():
            self.root.bind(seq, self._key_handler(fn))

    def _key_handler(self, fn: Callable[[], None]) -> Callable[[tk.Event], str | None]:
        return lambda _e: self._on_key(fn)

    def _on_key(self, fn: Callable[[], None]) -> str | None:
        if self.group is None:  # group list: let the list handle its keys
            return None
        fn()
        return "break"

    def _build_picker(self) -> ttk.Frame:
        ds = self.ds
        f = ttk.Frame(self.root, padding=12)
        ttk.Label(f, text="EgoMemReason", style="Title.TLabel").pack(anchor="w")
        info = (
            f"{ds.path}   |   {len(ds.questions)} questions at {len(ds.groups)} "
            f"(participant, query time) pairs   |   "
            + ("with the answer key" if ds.has_key else "answer key not public")
        )
        ttk.Label(f, text=info, style="Small.TLabel").pack(anchor="w", pady=(2, 0))
        ttk.Label(f, text=ds.frames.describe(), style="Small.TLabel").pack(anchor="w")
        gen = ds.gen
        if gen is not None:
            ttk.Label(f, text=self._gen_text(gen), font=self.f_bold).pack(
                anchor="w", pady=(6, 0)
            )
            ttk.Label(f, text=gen.describe(), style="Small.TLabel").pack(anchor="w")
        ttk.Frame(f, height=8).pack()

        bar = ttk.Frame(f)
        bar.pack(fill="x", pady=(0, 6))
        counts = ds.type_counts()
        types = list(QUERY_TYPES) + sorted(t for t in counts if t not in QUERY_TYPES)
        space = gen.space if gen is not None else {}

        def type_label(t: str) -> str:
            label = f"{t} ({counts[t]})"
            acc = accuracy(q for q in ds.questions if q.qtype == t)
            if acc is not None:
                return f"{label}  {pct(acc)}"
            return f"{label}  {space[t]:.1f} (Space)" if t in space else label

        self._choices: dict[str, dict[str, str | None]] = {
            "participant": {ALL: None, **{i: i for i in ds.identities()}},
            "type": {ALL: None, **{type_label(t): t for t in types if counts[t]}},
        }
        boxes = [("participant", 14), ("type", 42)]
        if gen is not None:
            self._choices["model"] = {ALL: None, **{r: r for r in RESULTS}}
            boxes.append(("model", 10))
        self._vars: dict[str, tk.StringVar] = {}
        for name, width in boxes:
            ttk.Label(bar, text=f"{name} ").pack(side="left")
            var = tk.StringVar(master=self.root)
            box = ttk.Combobox(
                bar,
                textvariable=var,
                values=list(self._choices[name]),
                state="readonly",
                width=width,
            )
            box.pack(side="left", padx=(0, 14))
            box.bind("<<ComboboxSelected>>", lambda _e: self._on_filter())
            self._vars[name] = var
        self.count_lbl = ttk.Label(bar, style="Small.TLabel")
        self.count_lbl.pack(side="right")

        ttk.Label(
            f, text="Double-click a group, or select it and press Enter, to open it."
        ).pack(anchor="w", pady=(0, 6))
        # packed before the list, so a short window shrinks the list, not this
        ttk.Button(f, text="Open selected group", command=self._open_selected).pack(
            side="bottom", anchor="e", pady=(8, 0)
        )
        body = ttk.Frame(f)
        body.pack(fill="both", expand=True)
        cols: tuple[str, ...] = ("query time", "questions", "types")
        if gen is not None:
            cols += ("model",)
        tree = ttk.Treeview(
            body, columns=cols, show="tree headings", selectmode="browse"
        )
        tree.heading("#0", text="participant")
        tree.column("#0", width=140, stretch=False)
        widths = {"query time": 150, "questions": 90, "types": 420, "model": 120}
        scored = accuracy(ds.questions) is not None
        headings = {"model": "model %" if scored else "model: letters"}
        for col in cols:
            tree.heading(col, text=headings.get(col, col))
            tree.column(
                col,
                width=widths[col],
                anchor="w" if col == "types" else "center",
                stretch=col == "types",
            )
        sb = ttk.Scrollbar(body, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        tree.bind("<Double-1>", lambda _e: self._open_selected())
        tree.bind("<Return>", lambda _e: self._open_selected())
        self.picker_tree = tree
        return f

    def _gen_text(self, gen: Generations) -> str:
        qs = self.ds.questions
        n = sum(q.pred is not None for q in qs)
        letters = sum(bool(q.pred and q.pred.letter) for q in qs)
        text = f"model {gen.model}   |   answers to {n}/{len(qs)} questions"
        if gen.unmatched:
            text += f" ({gen.unmatched} more match no question)"
        text += f", {letters} with an option letter"
        acc = accuracy(qs)
        if acc is not None:
            text += f"   |   accuracy {pct(acc)}"
        if "Overall" in gen.space:
            text += f"   |   leaderboard Space: overall {gen.space['Overall']:.1f}"
        return text

    def _build_player(self) -> ttk.Frame:
        assert self.group is not None
        group, pb = self.group, self.pb
        f = ttk.Frame(self.root, padding=8)
        f.columnconfigure(0, weight=1)
        f.rowconfigure(0, weight=1)

        # -- left: frames, timeline, controls
        left = ttk.Frame(f)
        left.grid(row=0, column=0, sticky="nsew")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        top = ttk.Frame(left)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        ttk.Button(
            top, text="◀ Groups (Esc)", command=self.close_group, takefocus=False
        ).pack(side="left")
        ttk.Label(top, text=f"  {group}", style="Header.TLabel").pack(side="left")
        n_all = len(self.ds.group_questions(group))
        info = f"   asked at the end   |   {len(self.questions)}"
        if len(self.questions) < n_all:
            info += f" of {n_all} questions ({self.flt.describe()})"
        else:
            info += " questions"
        ttk.Label(top, text=info, style="Small.TLabel").pack(side="left")
        ttk.Button(
            top,
            text="Next group ▶",
            command=lambda: self.next_group(1),
            takefocus=False,
        ).pack(side="right")
        ttk.Button(
            top,
            text="◀ Previous group",
            command=lambda: self.next_group(-1),
            takefocus=False,
        ).pack(side="right", padx=4)

        self.video = tk.Canvas(
            left, width=900, height=560, bg="black", highlightthickness=0
        )
        self.video.grid(row=1, column=0, sticky="nsew")
        self._img = self.video.create_image(450, 280, anchor="center")
        self._msg = self.video.create_text(
            450, 280, text=self.video_msg, fill="#d0d7de", font=self.f_body, width=700
        )
        self.video.bind("<Configure>", lambda _e: self._redisplay())

        self.timeline = tk.Canvas(
            left, height=48, bg="#f6f8fa", highlightthickness=0, cursor="hand2"
        )
        self.timeline.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        self.timeline.bind("<Configure>", lambda _e: self._draw_timeline())
        self.timeline.bind("<Button-1>", self._on_timeline)
        self.timeline.bind("<B1-Motion>", self._on_timeline)

        ctl = ttk.Frame(left)
        ctl.grid(row=3, column=0, sticky="ew", pady=(6, 0))
        buttons: list[ttk.Widget] = []

        def btn(
            text: str, cmd: Callable[[], None], width: int | None = None
        ) -> ttk.Button:
            b = ttk.Button(ctl, text=text, command=cmd, takefocus=False)
            if width:
                b.configure(width=width)
            b.pack(side="left", padx=2)
            buttons.append(b)
            return b

        btn("⏮ Start", self.restart, width=8)
        btn("« 10 min", lambda: self.skip(-self.BIG_SKIP_S), width=8)
        btn("« 1 min", lambda: self.skip(-self.SKIP_S), width=7)
        btn("‹ frame", lambda: self.step_frames(-1), width=7)
        self.play_btn = btn("▶ Play", self.play_pause, width=9)
        btn("frame ›", lambda: self.step_frames(1), width=7)
        btn("1 min »", lambda: self.skip(self.SKIP_S), width=7)
        btn("10 min »", lambda: self.skip(self.BIG_SKIP_S), width=8)
        btn("Query ⏭", self.to_end, width=8)
        ttk.Label(ctl, text="  speed").pack(side="left")
        btn("−", self.slower, width=3)
        self.speed_lbl = ttk.Label(ctl, width=8, anchor="center", font=self.f_bold)
        self.speed_lbl.pack(side="left")
        btn("+", self.faster, width=3)
        pos = ttk.Frame(left)
        pos.grid(row=4, column=0, sticky="ew", pady=(4, 0))
        self.frame_var = tk.BooleanVar(master=self.root, value=self.frame_mode)
        self.frame_check = ttk.Checkbutton(
            pos,
            text=f"only the {self.n_sampled} model frames (f)",
            variable=self.frame_var,
            command=lambda: self.set_frame_mode(self.frame_var.get()),
            takefocus=False,
        )
        self.frame_check.pack(side="right")
        buttons.append(self.frame_check)
        self.time_lbl = ttk.Label(pos, font=self.f_body)
        self.time_lbl.pack(side="left")
        self.path_lbl = ttk.Label(left, style="Small.TLabel")
        self.path_lbl.grid(row=5, column=0, sticky="w")
        if pb is None:
            for b in buttons:
                b.state(["disabled"])

        # -- right: question panel
        right = ttk.Frame(f, width=self.PANEL_W)
        right.grid(row=0, column=1, sticky="ns", padx=(10, 0))
        right.grid_propagate(False)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=3)
        right.rowconfigure(4, weight=2)
        self.q_header = ttk.Label(right, style="Header.TLabel")
        self.q_header.grid(row=0, column=0, sticky="w")
        self.q_meta = ttk.Label(
            right, style="Small.TLabel", wraplength=self.PANEL_W - 10
        )
        self.q_meta.grid(row=1, column=0, sticky="w", pady=(2, 6))

        self.text = tk.Text(
            right, wrap="word", font=self.f_body, relief="flat", padx=8, pady=8,
            bg="white", cursor="arrow", takefocus=False, height=14, tabs=("26p",),
        )  # fmt: skip
        self.text.grid(row=2, column=0, sticky="nsew")
        opt: dict[str, Any] = {
            "lmargin1": 6,
            "lmargin2": "26p",
            "spacing1": 3,
            "spacing3": 3,
        }
        self.text.tag_configure(
            "question", font=(self.f_header[0], 12, "bold"), spacing3=10
        )
        self.text.tag_configure("option", **opt)
        self.text.tag_configure(
            "correct", foreground="#116329", background="#dafbe1", **opt
        )
        self.text.tag_configure(
            "wrong", foreground="#82071e", background="#ffebe9", **opt
        )
        self.text.tag_configure(
            "picked", foreground="#0a3069", background="#ddf4ff", **opt
        )
        self.text.tag_configure("model_ok", foreground=GREEN, font=self.f_bold)
        self.text.tag_configure("model_bad", foreground=RED, font=self.f_bold)
        self.text.tag_configure("model_plain", foreground=BLUE, font=self.f_bold)
        self.text.tag_configure("model_none", foreground=GREY, font=self.f_bold)
        self.text.tag_configure("raw", foreground="#57606a")
        self.text.tag_configure("warn", foreground=AMBER)
        self.text.tag_configure(
            "section", font=self.f_bold, foreground="#57606a", spacing1=14
        )
        self.text.tag_configure("scene", foreground="#57606a", spacing1=2)
        self.text.configure(state="disabled")

        nav = ttk.Frame(right)
        nav.grid(row=3, column=0, sticky="ew", pady=6)
        ttk.Button(
            nav,
            text="◀ Previous question",
            command=lambda: self.browse(-1),
            takefocus=False,
        ).pack(side="left")
        ttk.Button(
            nav, text="Next question ▶", command=lambda: self.browse(1), takefocus=False
        ).pack(side="right")

        qf = ttk.Frame(right)
        qf.grid(row=4, column=0, sticky="nsew")
        with_model = self.ds.gen is not None
        widths = {"type": 80}
        if self.ds.has_key:
            widths["answer"] = 56
        if with_model:
            widths["model"] = 64
        cols = (*widths, "question")
        qt = ttk.Treeview(
            qf, columns=cols, show="tree headings", selectmode="browse", takefocus=False
        )
        qt.heading("#0", text="#")
        qt.column("#0", width=40, stretch=False, anchor="e")
        for col, w in widths.items():
            qt.heading(col, text=col)
            qt.column(col, width=w, stretch=False, anchor="center")
        qt.heading("question", text="question", anchor="w")
        qt.column("question", width=200, stretch=True)
        for i, q in enumerate(self.questions):
            model, tag = model_cell(q)
            values = (
                TYPE_LABELS.get(q.qtype, q.qtype),
                *((q.answer or "-",) if self.ds.has_key else ()),
                *((model,) if with_model else ()),
                " ".join(q.question.split()),
            )
            tags = (tag,) if with_model and tag else ()
            qt.insert("", "end", iid=str(i), text=str(i + 1), values=values, tags=tags)
        qt.tag_configure("ok", foreground=GREEN)
        qt.tag_configure("bad", foreground=RED)
        qt.tag_configure("none", foreground=GREY)
        sb = ttk.Scrollbar(qf, orient="vertical", command=qt.yview)
        qt.configure(yscrollcommand=sb.set)
        qt.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        qt.bind("<<TreeviewSelect>>", self._on_question_row)
        self.qtree = qt
        return f

    # ---- group list ------------------------------------------------------- #
    def set_filter(self, flt: Filter) -> None:
        """Show the groups with questions passing flt (and select it in the bar)."""
        self.flt = flt
        for name, value in (
            ("participant", flt.identity),
            ("type", flt.qtype),
            ("model", flt.result),
        ):
            if name not in self._vars:  # no model filter without generations
                continue
            shown = [k for k, v in self._choices[name].items() if v == value]
            self._vars[name].set(shown[0] if shown else ALL)
        self.refresh_rows()

    def _on_filter(self) -> None:
        def chosen(name: str) -> str | None:
            var = self._vars.get(name)
            return None if var is None else self._choices[name].get(var.get())

        self.flt = Filter(chosen("participant"), chosen("type"), chosen("model"))
        self.refresh_rows()
        self.picker_tree.focus_set()

    def refresh_rows(self) -> None:
        self.rows = group_rows(self.ds, self.flt)
        tree = self.picker_tree
        selected = list(tree.selection())
        tree.delete(*tree.get_children())
        for r in self.rows:
            values: tuple[str | int, ...] = (
                fmt_time(r.t),
                r.n_questions,
                r.types_text(),
            )
            if self.ds.gen is not None:
                values += (r.model_text(),)
            tree.insert("", "end", iid=r.key, text=r.identity, values=values)
        keep = [s for s in selected if tree.exists(s)]
        if keep or self.rows:
            self._select_row(keep[0] if keep else self.rows[0].key)
        n = sum(r.n_questions for r in self.rows)
        text = f"{len(self.rows)} groups, {n} questions"
        shown = [q for r in self.rows for q in r.questions]
        acc = accuracy(shown)
        if acc is not None:
            text += f", accuracy {pct(acc)}"
        self.count_lbl.configure(text=text)

    def _select_row(self, key: str) -> None:
        tree = self.picker_tree
        if tree.exists(key):
            tree.selection_set(key)
            tree.focus(key)
            tree.see(key)

    def _open_selected(self) -> None:
        sel = self.picker_tree.selection()
        if sel:
            self.open_group(sel[0])

    # ---- screens ---------------------------------------------------------- #
    def open_group(self, key: str, question: Question | None = None) -> None:
        """Show the player for a group (just its questions if it has no frames)."""
        qs_all = self.ds.group_questions(key)
        if not qs_all:
            return
        identity, t_query = qs_all[0].identity, qs_all[0].t
        self.close_group()
        frames: list[Frame] = []
        msg = ""
        src = self.ds.frames
        if not src.found:
            msg = f"No frames: {src.describe()}"
        else:
            self.root.configure(cursor="watch")
            self.root.title(f"EgoMemReason | reading the frames of {identity} ...")
            self.root.update_idletasks()
            try:
                n = src.before(identity, t_query)
                frames = src.frames(identity)[:n]
            except (OSError, ValueError) as e:
                msg = f"Could not read the frames of {identity}:\n{e}"
            finally:
                self.root.configure(cursor="")
            if not frames and not msg:
                n_all = len(src.frames(identity))
                msg = (
                    f"No frames of {identity} before {fmt_time(t_query)}"
                    f" ({n_all:,} frames of {identity} in {src.describe()})"
                )
        self.group, self.t_query, self.frames = key, t_query, frames
        self.video_msg = msg
        self.pb = None
        if frames:
            self.pb = Playback([f.t for f in frames], self.n_sampled)
            self.pb.set_frame_mode(self.frame_mode)
            self.pb.to_end()  # the questions are asked here
        self.questions = self.ds.group_questions(key, self.flt) or qs_all
        self.q_index = 0
        if question is not None and question in self.questions:
            self.q_index = self.questions.index(question)
        self.picker.pack_forget()
        self.player = self._build_player()
        self.player.pack(fill="both", expand=True)
        self._set_title(key)
        self.root.focus_set()  # keys go to the player, not the hidden group list
        self.root.update_idletasks()
        self._update_panel()
        self._render()
        if self.pb is not None:
            self._after = self.root.after(self.POLL_MS, self._tick)

    def close_group(self) -> None:
        if self._after is not None:
            self.root.after_cancel(self._after)
            self._after = None
        self.reader.close()
        key = self.group
        self.group, self.pb, self._photo, self.frames = None, None, None, []
        self.questions, self.q_index = [], None
        if self.player is not None:
            self.player.destroy()
            self.player = None
        if not self.picker.winfo_ismapped():
            self.picker.pack(fill="both", expand=True)
        self._set_title()
        if key is not None:
            self._select_row(key)
        self.picker_tree.focus_set()

    def next_group(self, delta: int) -> None:
        """Open the group delta rows away in the group list."""
        ids = [r.key for r in self.rows]
        if self.group is None or not ids:
            return
        if self.group in ids:
            i = ids.index(self.group) + delta
        else:
            i = 0 if delta > 0 else len(ids) - 1
        if 0 <= i < len(ids):
            self.open_group(ids[i])

    # ---- player actions --------------------------------------------------- #
    def _act(self, fn: Callable[[Playback], object]) -> None:
        if self.pb is not None:
            fn(self.pb)
            self._render()

    def play_pause(self) -> None:
        self._last, self._acc = time.perf_counter(), 0.0
        self._act(Playback.play_pause)

    def skip(self, seconds: float) -> None:
        self._act(lambda pb: pb.skip(seconds))

    def step_frames(self, n: int) -> None:
        self._act(lambda pb: pb.step(n))

    def restart(self) -> None:
        self._act(lambda pb: pb.seek(0))

    def to_end(self) -> None:
        self._act(Playback.to_end)

    def faster(self) -> None:
        self._act(Playback.faster)

    def slower(self) -> None:
        self._act(Playback.slower)

    def set_frame_mode(self, on: bool) -> None:
        """Show only the sampled frames a model gets (on), or all of them."""
        self.frame_mode = on
        if self.group is not None and self.frame_var.get() != on:
            self.frame_var.set(on)
        self._last, self._acc = time.perf_counter(), 0.0
        self._act(lambda pb: pb.set_frame_mode(on))

    def toggle_frame_mode(self) -> None:
        self.set_frame_mode(not self.frame_mode)

    def advance(self, n: int = 1) -> None:
        """Play forward n frames (the timer calls this while playing)."""
        self._act(lambda pb: pb.advance(n))

    def browse(self, delta: int) -> None:
        if self.q_index is not None:
            self.select(self.q_index + delta)

    def select(self, i: int) -> None:
        """Show question i in the panel."""
        if not self.questions:
            return
        i = min(max(i, 0), len(self.questions) - 1)
        if i != self.q_index:
            self.q_index = i
            self._update_panel()

    def _tick(self) -> None:
        self._after = None
        pb = self.pb
        if pb is None:
            return
        delay = self.POLL_MS
        if not pb.paused:
            now = time.perf_counter()
            rate = pb.rate
            # if decoding can't keep up, skip frames, but owe at most ~0.5 s
            self._acc = min(self._acc + (now - self._last) * rate, rate * 0.5 + 1)
            self._last = now
            n = int(self._acc)
            if n >= 1:
                self._acc -= n
                self.advance(n)
            if pb.paused:
                self._acc = 0.0
            else:
                delay = max(1, int((1.0 - self._acc) / rate * 1000))
        self._after = self.root.after(delay, self._tick)

    def _on_question_row(self, _e: object) -> None:
        sel = self.qtree.selection()
        if sel and int(sel[0]) != self.q_index:
            self.select(int(sel[0]))
        self.root.focus_set()  # keep arrow keys / space for the player

    def _on_timeline(self, e: tk.Event) -> None:
        pb = self.pb
        if pb is None:
            return
        x0, x1 = self._tl_x
        frac = min(max((e.x - x0) / max(1, x1 - x0), 0.0), 1.0)
        # coalesce drags: decode only the latest position
        if self._seek_to is None:
            self.root.after(15, self._do_timeline_seek)
        self._seek_to = round(frac * (pb.n_frames - 1))

    def _do_timeline_seek(self) -> None:
        f, self._seek_to = self._seek_to, None
        if f is not None:
            self._act(lambda pb: pb.seek(f))

    # ---- drawing ---------------------------------------------------------- #
    def _render(self) -> None:
        """Draw the frame, timeline and playback labels."""
        pb = self.pb
        if pb is not None:
            fr = self.frames[pb.frame]
            img = self.reader.read(fr)
            if img is not None:
                self._show_frame(img)
                self.video.itemconfigure(self._msg, text="")
            else:
                self._photo = None
                self.video.itemconfigure(self._img, image="")
                self.video.itemconfigure(self._msg, text=f"Could not read\n{fr.path}")
            self.play_btn.configure(text="⏸ Pause" if not pb.paused else "▶ Play")
            self.speed_lbl.configure(text=f"{pb.speed} f/s")
            self.time_lbl.configure(text=position_text(pb, self.t_query))
            where = fr.path if fr.offset is None else f"{fr.path} at {fr.offset:g} s"
            self.path_lbl.configure(text=where)
        self._draw_timeline()

    def _canvas_size(self, c: tk.Canvas) -> tuple[int, int]:
        w, h = c.winfo_width(), c.winfo_height()
        if w < 10 or h < 10:  # not laid out yet
            w, h = int(c["width"]), int(c["height"])
        return w, h

    def _show_frame(self, frame: Any) -> None:
        c = self.video
        w, h = self._canvas_size(c)
        self._photo = frame_to_photo(frame, w, h, self.root)
        c.itemconfigure(self._img, image=self._photo)
        c.coords(self._img, w // 2, h // 2)

    def _redisplay(self) -> None:
        if self.pb is not None:
            img = self.reader.read(self.frames[self.pb.frame])
            if img is not None:
                self._show_frame(img)
        w, h = self._canvas_size(self.video)
        self.video.coords(self._msg, w // 2, h // 2)

    def _update_panel(self) -> None:
        """Show the current question (and what the video covers) in the panel."""
        i = self.q_index
        if i is None or not self.questions:
            self.q_header.configure(text="No questions", foreground=GREY)
            self.q_meta.configure(text="")
            lines: list[tuple[str, str]] = []
        else:
            q = self.questions[i]
            self.q_header.configure(
                text=f"Question {i + 1}/{len(self.questions)}", foreground=""
            )
            self.q_meta.configure(text=meta_text(q))
            lines = question_lines(q, with_model=self.ds.gen is not None)
        if self.pb is not None:
            lines += video_lines(self.pb.times, self.t_query, self.n_sampled)
        t = self.text
        t.configure(state="normal")
        t.delete("1.0", "end")
        for text, tag in lines:
            t.insert("end", text, tag)
        t.configure(state="disabled")
        if i is not None and self.questions:
            iid = str(i)
            if self.qtree.selection() != (iid,):
                self.qtree.selection_set(iid)
            self.qtree.see(iid)

    def _draw_timeline(self) -> None:
        if self.group is None:
            return
        c = self.timeline
        c.delete("all")
        w, h = self._canvas_size(c)
        x0, x1, y0, y1 = 8, w - 8, 22, h - 8
        self._tl_x = (x0, x1)
        c.create_rectangle(x0, y0, x1, y1, fill="#d0d7de", outline="")
        pb = self.pb
        if pb is None:
            return
        last = max(1, pb.n_frames - 1)

        def X(frame: int) -> float:
            return x0 + (x1 - x0) * frame / last

        x = X(pb.frame)
        c.create_rectangle(x0, y0, x, y1, fill="#afb8c1", outline="")
        # a separator and label at the first frame of each day
        prev = None
        for i, d in day_starts(pb.times):
            xd = X(i)
            if i:
                c.create_line(xd, y0 - 4, xd, y1, fill="#57606a", width=1)
            if prev is None or xd - prev > 30:
                c.create_text(
                    xd + 3, 2, text=f"DAY{d}", anchor="nw", font=self.f_small,
                    fill="#57606a",
                )  # fmt: skip
                prev = xd
        if pb.frame_mode:  # a tick per sampled frame
            for f in pb.sample:
                c.create_line(X(f), y0 - 2, X(f), y1 + 2, fill=BLUE, width=1)
        c.create_line(x, y0 - 6, x, y1 + 6, fill="#24292f", width=2)


def day_starts(times: list[float]) -> list[tuple[int, int]]:
    """(index of its first frame, day) for each day the frames cover."""
    out: list[tuple[int, int]] = []
    if not times:
        return out
    d, end = day_of(times[0]), len(times)
    i = 0
    while i < end:
        out.append((i, d))
        i = bisect.bisect_left(times, (d + 1) * DAY, i)
        if i < end:
            d = day_of(times[i])
    return out


# --------------------------------------------------------------------------- #
def resolve_type(s: str) -> str:
    """A query type from its name or its short label, any case, or a unique prefix."""
    s_l = " ".join(s.split()).lower()
    names = {t: (t.lower(), TYPE_LABELS[t].lower()) for t in QUERY_TYPES}
    for t, keys in names.items():
        if s_l in keys:
            return t
    hits = [t for t, keys in names.items() if any(k.startswith(s_l) for k in keys)]
    if len(hits) == 1:
        return hits[0]
    raise argparse.ArgumentTypeError(
        f"unknown query type {s!r}: one of {', '.join(QUERY_TYPES)}"
    )


def resolve_identity(s: str) -> str:
    """A participant from its id (A1_JAKE), number (A1) or name (jake), any case."""
    s_u = s.strip().upper()
    hits = [i for i in IDENTITIES if s_u in (i, *i.split("_"))]
    if len(hits) == 1:
        return hits[0]
    raise argparse.ArgumentTypeError(
        f"unknown participant {s!r}: one of {', '.join(IDENTITIES)}"
    )


def positive_int(s: str) -> int:
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {n}")
    return n


def _env_path(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v) if v else default


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ann = _env_path("EGOMEM_DATA", DEFAULT_ANN)
    egolife = _env_path("EGOLIFE_FRAMES_INDEX", DEFAULT_EGOLIFE)
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "gen",
        nargs="?",
        type=Path,
        help=(
            "model answers to show: an avp/k8s run folder, its predictions.jsonl, "
            "submission.json, or an eval script's output json"
        ),
    )
    ap.add_argument(
        "--ann",
        type=Path,
        default=ann,
        help=f"questions file or folder (default: {ann})",
    )
    ap.add_argument(
        "--egolife",
        type=Path,
        default=egolife,
        help=f"frames index, its folder or the EgoLife frames (default: {egolife})",
    )
    ap.add_argument(
        "--identity", type=resolve_identity, help="only this participant's questions"
    )
    ap.add_argument(
        "--type",
        dest="qtype",
        type=resolve_type,
        help="only this query type (name, or Tracking, Counting, Ordering, ...)",
    )
    ap.add_argument(
        "--result",
        choices=RESULTS,
        help="with generations: only questions the model got right / wrong (needs "
        "the answer key), answered without a key (unscored), gave no option "
        "letter for (unparsed), or has no answer for (missing)",
    )
    ap.add_argument(
        "--question", help="open this question's group (example_id or p_id)"
    )
    ap.add_argument(
        "--frame-mode",
        action="store_true",
        help="start showing only the frames a model gets (toggle with f)",
    )
    ap.add_argument(
        "--frames",
        type=positive_int,
        help=(
            "frames per question a model gets, for frame mode (default: the most a "
            f"loaded run gave, else {N_SAMPLED})"
        ),
    )
    return ap.parse_args(argv)


def load(args: argparse.Namespace) -> tuple[Dataset, Filter, Question | None, int]:
    """The dataset, the initial filter, the question to open and the frame count."""
    ds = Dataset(args.ann, FrameSource(args.egolife))
    n_sampled = args.frames
    if args.gen is not None:
        gen = Generations(args.gen)
        ds.attach(gen)
        n_sampled = n_sampled or gen.frame_count()
    elif args.result:
        raise ValueError("--result needs a generation file")
    flt = Filter(args.identity, args.qtype, args.result)
    q = ds.resolve_question(args.question) if args.question else None
    return ds, flt, q, n_sampled or N_SAMPLED


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        ds, flt, question, n_sampled = load(args)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))
    if sys.platform == "win32":  # sharp text on high-DPI screens
        try:
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)  # type: ignore[attr-defined]
        except (AttributeError, OSError):
            pass
    root = tk.Tk()
    app = App(root, ds, flt, frame_mode=args.frame_mode, n_sampled=n_sampled)
    if question is not None:
        app.open_group(question.group, question)
    root.mainloop()


if __name__ == "__main__":
    main()
