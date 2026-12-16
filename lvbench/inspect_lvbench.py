#!/usr/bin/env python
"""Browse the LVBench questions next to their videos.

Usage example:
    python ./lvbench/inspect_lvbench.py
    python ./lvbench/inspect_lvbench.py --video Cm73ma6Ibcs
    python ./lvbench/inspect_lvbench.py --uid 61
    python ./lvbench/inspect_lvbench.py --category sport --type TG --window unseen
    python ./lvbench/inspect_lvbench.py lvbench/runs/<run> --result wrong

--root is LVBench's data folder (../LVBench/data, https://github.com/zai-org/LVBench)
holding video_info.meta.jsonl from https://huggingface.co/datasets/zai-org/LVBench
(`hf download zai-org/LVBench video_info.meta.jsonl --repo-type dataset
--local-dir <root>`), or that file itself. It has a line per video (103), with
the video's questions (1549 in all):

    {"key": <YouTube id>,
     "type": <category: cartoon, documentary, live, selfmedia, sport or tv>,
     "video_info": {"duration_minutes", "fps", "resolution": {"width", "height"}},
     "qa": [{"uid", "question" (with its options "(A) ..." to "(D) ..." on lines
             of their own), "answer" (the letter), "question_type" (one to three
             of the six core capabilities), "time_reference" ("MM:SS-MM:SS")}]}

lmms-eval's copy (https://huggingface.co/datasets/lmms-eval/LVBench: a row per
question, with its video's key but no video_info) works too, as .jsonl or
.parquet (which needs pandas).

--videos is searched, subfolders included, for each video: <key>.mp4 (or .mkv,
.webm, ...) as in lmms-eval's video cache, "<title> [<key>].mp4" as yt-dlp names
them, or the numbered files of LVBench's scripts/download.sh (video2dataset),
whose .json sidecars hold the YouTube url. Videos that are missing can still be
browsed.

The window first lists the videos with their question counts, filtered by
category, question type (a question has up to three), and whether a question's
time reference holds any of the frames a model is given (see frame mode). The
"seen @32f" column counts the questions whose time reference does. Double-click
a video (or --video) to play it next to its questions, in the order of their
time references: the selected question with its options and the correct one
highlighted, its time reference, and the video's info. Selecting a question (or
--uid) pauses the video at the start of its time reference, which the timeline
marks; Play then stops at its end (g goes back to its start).

Generations: pass a model's answers to show them, joined to the questions on
their uid: LVBench's own answer file (a json object uid -> option letter, which
its scripts/test_acc.py scores by exact match), or an lmms-eval lvbench log (or
the run folder holding it): <task>.json with a "logs" list, or
<date>_samples_lvbench.jsonl (the model name comes from the <date>_results.json
beside it). The video list then shows the model's accuracy per video, and
overall (right over answered, LVBench's "Overall") for the current filter, which
can also pick the questions the model got right, wrong, or has no answer for.
The type box gives the accuracy per question type; a question counts for each of
its types, as in the leaderboard's ER, EU, KIR, TG, Rea and Sum. The question
panel marks the option the model picked, with its raw output when that is more
than the letter. Right or wrong is LVBench's exact match for its answer file,
and lmms-eval's lvbench_score where the log has it; otherwise the option letter
read from the output: a leading "B", "(B)" or "B." (as LVBench's polish_answer
reads it), else the first "answer is B", "(B)" or "B." in it. A note says when
that letter disagrees with the file's own verdict.

Frame mode (f, or --frame-mode) shows only the frames a model is given: the 32
evenly spaced frames, first to last, that lmms-eval's video loaders pick
(`np.linspace(0, n_frames - 1, 32, dtype=int)`; change the count with --frames).
The timeline marks them, seeks snap to the nearest one, the frame and skip
controls move between them, and Play shows them as a slideshow of 2 per second
(times the speed). With an hour of video per 32 frames, most time references
hold none of them: the question panel says which do, or how far off the nearest
one is (counted with video_info's fps and duration, or the video file's own once
it is open).

Controls (buttons, or keys)
---------------------------
    space            play / pause (stops at the end of the question's time
                     reference when played from inside it)
    g                to the start of the question's time reference
    f                frame mode on / off
    <- / ->          back / forward 10 s   (shift: 60 s)
    , / .            one frame back / forward (pauses); a sampled frame in
                     frame mode
    Home             back to the start
    [ / ]            slower / faster (0.25x .. 16x)
    p / n, up / dn   previous / next question; clicking a row does the same
    PgUp / PgDn      previous / next video of the list
    click timeline   seek
    Esc              back to the video list

Needs OpenCV (pip install opencv-python) and Tk (part of most Python installs).
"""

from __future__ import annotations

import argparse
import bisect
import collections
import importlib
import json
import math
import re
import sys
import time
import tkinter as tk
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import font as tkfont
from tkinter import ttk
from typing import Any

GIT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = GIT_DIR / "LVBench" / "data"
DEFAULT_VIDEOS = GIT_DIR / "LVBench" / "scripts" / "videos"  # download.sh's output
META_FILE = "video_info.meta.jsonl"
VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v")

CATEGORIES = ("cartoon", "documentary", "live", "selfmedia", "sport", "tv")
# The six core capabilities, in the order of the paper's tables and leaderboard
QUESTION_TYPES = (
    "entity recognition",
    "event understanding",
    "key information retrieval",
    "temporal grounding",
    "reasoning",
    "summarization",
)
TYPE_ABBR = {
    "entity recognition": "ER",
    "event understanding": "EU",
    "key information retrieval": "KIR",
    "temporal grounding": "TG",
    "reasoning": "Rea",
    "summarization": "Sum",
}
COVERAGE = ("seen", "unseen")  # time reference with some / none of the model frames

SPEEDS = (0.25, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0, 16.0)
N_SAMPLED = 32  # frames per video a model gets, by default
SLIDE_FPS = 2.0  # sampled frames shown per second when playing in frame mode


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
_OPTION = re.compile(r"\s*\(([A-Z])\)\s*(.*)")


def split_options(text: str) -> tuple[str, list[tuple[str, str]]]:
    """A question's text without its options, and the options as (letter, text).

    LVBench puts each option on a line of its own, "(A) ..."; a later line that
    is not an option continues the one before it.
    """
    stem: list[str] = []
    options: list[tuple[str, str]] = []
    for line in text.splitlines():
        m = _OPTION.fullmatch(line)
        if m:
            options.append((m.group(1), m.group(2).strip()))
        elif options:
            letter, prev = options[-1]
            options[-1] = (letter, f"{prev} {line.strip()}".strip())
        else:
            stem.append(line)
    return "\n".join(stem).strip(), options


def parse_clock(s: str) -> float | None:
    """Seconds in "SS", "MM:SS" or "H:MM:SS" (minutes may pass 59: "101:23")."""
    parts = s.strip().split(":")
    if not 1 <= len(parts) <= 3:
        return None
    secs = 0.0
    for p in parts:
        try:
            v = float(p)
        except ValueError:
            return None
        if not math.isfinite(v) or v < 0:
            return None
        secs = secs * 60 + v
    return secs


def parse_time_reference(ref: str) -> tuple[float | None, float | None]:
    """(start, end) in seconds of a "MM:SS-MM:SS" time reference.

    A missing end ("12:01-None") is the start; a missing start makes both None.
    """
    a, sep, b = ref.partition("-")
    start = parse_clock(a)
    if start is None:
        return None, None
    end = parse_clock(b) if sep else None
    return start, start if end is None else end


def _uid_key(uid: str) -> tuple[int, int, str]:
    return (0, int(uid), "") if uid.isdigit() else (1, 0, uid)


def _listify(v: Any) -> list[Any]:
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    return list(v)


@dataclass
class Question:
    uid: str
    key: str  # the video's YouTube id
    category: str  # the video's "type"
    qtypes: tuple[str, ...]  # "question_type": one to three core capabilities
    question: str  # without its options
    options: list[tuple[str, str]]  # (letter, text)
    answer: str  # the correct option's letter
    time_reference: str  # as given, e.g. "04:19-08:41"
    start: float | None = None  # seconds
    end: float | None = None
    n_seen: int | None = None  # model frames in the time reference (count_seen)
    pred: Prediction | None = None  # the model's answer, with a generation file

    @classmethod
    def from_json(cls, d: dict[str, Any], key: str, category: str) -> Question:
        stem, options = split_options(str(d.get("question", "")))
        if not options:  # a copy may list them apart
            opts = _listify(d.get("options"))
            options = [(chr(65 + i), str(o).strip()) for i, o in enumerate(opts)]
        ref = str(d.get("time_reference") or "").strip()
        start, end = parse_time_reference(ref)
        return cls(
            uid=str(d.get("uid", "")).strip(),
            key=key,
            category=category,
            qtypes=tuple(str(t) for t in _listify(d.get("question_type"))),
            question=stem,
            options=options,
            answer=str(d.get("answer", "")).strip(),
            time_reference=ref,
            start=start,
            end=end,
        )

    @property
    def window(self) -> tuple[float, float] | None:
        """The time reference in seconds, from the start of its first second to
        the end of its last (references are in whole seconds). 13 references
        end before they start ("33:52-33:46"): they are read the other way round."""
        if self.start is None or self.end is None:
            return None
        a, b = sorted((self.start, self.end))
        return a, b + 1.0

    @property
    def letters(self) -> str:
        return "".join(letter for letter, _ in self.options) or "ABCD"

    def types_text(self) -> str:
        """The question types as the leaderboard abbreviates them, e.g. "EU+TG"."""
        return "+".join(TYPE_ABBR.get(t, t) for t in self.qtypes)


def question_order(q: Question) -> tuple[bool, float, tuple[int, int, str]]:
    """Sort key: time reference (none last), then uid."""
    w = q.window
    return w is None, w[0] if w else 0.0, _uid_key(q.uid)


def _num(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and x > 0 else None


def _dict(v: Any) -> dict[str, Any]:
    return v if isinstance(v, dict) else {}


@dataclass
class Video:
    key: str  # YouTube id
    category: str
    duration: float | None = None  # seconds, from video_info
    fps: float | None = None
    width: int | None = None
    height: int | None = None
    questions: list[Question] = field(default_factory=list)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Video:
        key, category = str(d.get("key", "")).strip(), str(d.get("type", ""))
        info = _dict(d.get("video_info"))
        res = _dict(info.get("resolution"))
        minutes, w, h = (
            _num(info.get("duration_minutes")),
            _num(res.get("width")),
            _num(res.get("height")),
        )
        return cls(
            key=key,
            category=category,
            duration=None if minutes is None else minutes * 60,
            fps=_num(info.get("fps")),
            width=None if w is None else int(w),
            height=None if h is None else int(h),
            questions=[
                Question.from_json(qa, key, category)
                for qa in d.get("qa") or []
                if isinstance(qa, dict)
            ],
        )

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.key}"

    @property
    def n_frames(self) -> int | None:
        if self.duration is None or self.fps is None:
            return None
        return max(1, round(self.duration * self.fps))

    def resolution(self) -> str:
        return f"{self.width}×{self.height}" if self.width and self.height else ""


def find_questions_file(root: Path) -> Path:
    """The questions at root: a file, or video_info.meta.jsonl (else a parquet
    file, as in lmms-eval's copy) in the folder root."""
    root = Path(root)
    if root.is_file():
        return root
    cands = [root / META_FILE]
    if root.is_dir():
        cands += sorted(root.glob("*.parquet")) + sorted(root.glob("data/*.parquet"))
    for p in cands:
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"LVBench questions not found: {root / META_FILE}  (use --root, see --help)"
    )


def read_records(path: Path) -> list[dict[str, Any]]:
    """The json objects in a .jsonl, .json or .parquet file."""
    if path.suffix == ".parquet":
        try:
            pd = importlib.import_module("pandas")
        except ImportError as e:
            raise ValueError(f"Reading {path} needs pandas (pip install pandas)") from e
        rows = pd.read_parquet(path).to_dict("records")
        return [
            {str(k): v.tolist() if hasattr(v, "tolist") else v for k, v in r.items()}
            for r in rows
        ]
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        d = json.loads(text)
        rows = d if isinstance(d, list) else [d]
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return [r for r in rows if isinstance(r, dict)]


_YT_URL_ID = re.compile(r"(?:[?&]v=|youtu\.be/|/shorts/|/embed/)([\w-]{11})")
_BRACKET_ID = re.compile(r"\[([\w-]{11})\]$")


def video_key(path: Path, keys: Collection[str]) -> str | None:
    """Which of keys a video file is: by its name, a yt-dlp "[<id>]" suffix, or
    the url in its .json sidecar (video2dataset's output)."""
    stem = path.stem
    if stem in keys:
        return stem
    m = _BRACKET_ID.search(stem)
    if m and m.group(1) in keys:
        return m.group(1)
    side = path.with_suffix(".json")
    if not side.is_file():
        return None
    try:
        d = json.loads(side.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict):
        return None
    cands = []
    m = _YT_URL_ID.search(str(d.get("url") or ""))
    if m:
        cands.append(m.group(1))
    meta = d.get("yt_meta_dict")
    info = meta.get("info") if isinstance(meta, dict) else None
    if isinstance(info, dict) and info.get("id"):
        cands.append(str(info["id"]))
    return next((c for c in cands if c in keys), None)


def index_videos(videos_dir: Path | None, keys: Collection[str]) -> dict[str, Path]:
    """Key -> video file, for the videos found under videos_dir."""
    out: dict[str, Path] = {}
    if videos_dir is None or not Path(videos_dir).is_dir():
        return out
    for p in sorted(Path(videos_dir).rglob("*")):
        if p.suffix.lower() in VIDEO_EXTS and p.is_file():
            key = video_key(p, keys)
            if key is not None:
                out.setdefault(key, p)
    return out


# --------------------------------------------------------------------------- #
# Frames a model gets, and the time references they fall in
# --------------------------------------------------------------------------- #
def sample_frames(n_frames: int, k: int = N_SAMPLED) -> list[int]:
    """The k frames a model is given, for a video of n_frames.

    Same as `np.linspace(0, n_frames - 1, k, dtype=int)` in lmms-eval's
    llava_onevision, llava_vid and longva video loaders: evenly spaced from the
    first frame to the last, with repeats when the video has fewer than k frames.
    """
    last = max(0, n_frames - 1)
    if k <= 1:
        return [0] * max(k, 0)
    step = last / (k - 1)  # numpy's arithmetic, so the floor lands identically
    return [math.floor(i * step) for i in range(k - 1)] + [last]


def window_frames(q: Question, fps: float, n_frames: int) -> tuple[int, int] | None:
    """The first and last frame shown in q's time reference (None if it has none,
    or it is past the end of the video)."""
    w = q.window
    if w is None or fps <= 0:
        return None
    # frame f shows at f / fps; the 1e-6 keeps float noise off whole frames
    first = max(0, math.ceil(w[0] * fps - 1e-6))
    last = min(n_frames - 1, math.ceil(w[1] * fps - 1e-6) - 1)
    return (first, last) if first <= last else None


def frames_in(sample: list[int], span: tuple[int, int]) -> list[int]:
    """Indices in sample of the frames within span (first, last)."""
    lo = bisect.bisect_left(sample, span[0])
    hi = bisect.bisect_right(sample, span[1])
    return list(range(lo, hi))


def nearest_frame(sample: list[int], span: tuple[int, int]) -> int:
    """Index in sample of the frame closest to span (first, last), the earlier
    one on ties."""
    first, last = span
    return min(
        range(len(sample)), key=lambda j: max(first - sample[j], sample[j] - last)
    )


def count_seen(
    questions: list[Question], fps: float | None, n_frames: int | None, k: int
) -> None:
    """Set each question's n_seen: how many of the k model frames fall in its
    time reference (None if that is unknown)."""
    if not fps or not n_frames:
        for q in questions:
            q.n_seen = None
        return
    sample = sample_frames(n_frames, k)
    for q in questions:
        span = window_frames(q, fps, n_frames)
        q.n_seen = None if span is None else len(frames_in(sample, span))


# --------------------------------------------------------------------------- #
# Generations (a model's answers)
# --------------------------------------------------------------------------- #
METRIC = "lvbench_score"  # lmms-eval's per-question score key
RESULTS = ("right", "wrong", "missing")  # Prediction.verdict, or no answer
PRED_KEYS = ("prediction", "pred", "response", "output", "model_answer")


def parse_answer(raw: str, letters: str = "ABCD") -> str:
    """The option letter in a model output ("" if none).

    A leading letter ("B", "(B)", "B.", "B) Snowy"), as LVBench's polish_answer
    reads it (but not the B of "Based on ..."), else the first "answer is X",
    "(X)", or "X." / "X)" / "X:" / lone X at the end, for an option letter X.
    """
    opt = f"[{re.escape(letters)}]"
    m = re.match(rf"\s*[(\[]?\s*({opt})(?!\w)", raw)
    if m:
        return m.group(1)
    for pat in (
        rf"(?i:answer|option|choice)\s*(?:is\s*|:\s*)?[(\[]?({opt})(?!\w)",
        rf"\(({opt})\)",
        rf"(?<![\w(])({opt})(?:[.):]|\s*$)",
    ):
        m = re.search(pat, raw)
        if m:
            return m.group(1)
    return ""


@dataclass
class Answer:
    """A model's answer to a question, as its generation file has it."""

    raw: str
    score: float | None = None  # the file's own score, if it has one
    exact: bool = False  # LVBench's answer file: scored by exact match
    ground_truth: str | None = None
    prompt: str = ""


@dataclass
class Prediction:
    raw: str  # the model's output
    parsed: str  # the option letter read from it ("" if none)
    score: float  # 1 right, 0 wrong
    scored_by: str  # "LVBench" (exact match), "lmms-eval" or "parsed"
    ground_truth: str | None = None  # as the generation file has it
    prompt: str = ""

    @property
    def verdict(self) -> str:
        return "right" if self.score >= 1 else "wrong"


def make_prediction(q: Question, a: Answer) -> Prediction:
    parsed = parse_answer(a.raw, q.letters)
    if a.exact:  # as compute_accuracy does: model_answer == qa["answer"]
        score, by = float(a.raw == q.answer), "LVBench"
    elif a.score is not None:
        score, by = a.score, "lmms-eval"
    else:
        score, by = float(parsed == q.answer), "parsed"
    return Prediction(a.raw, parsed, score, by, a.ground_truth, a.prompt)


def find_generation_file(path: Path) -> Path:
    """The generation file at path, or the only lmms-eval log in the folder path."""
    path = Path(path)
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"Generation file not found: {path}")
    hits = sorted(path.rglob("lvbench.json"))
    hits += sorted(path.rglob("*_samples_lvbench*.jsonl"))
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise FileNotFoundError(
            f"No lvbench.json or *_samples_lvbench.jsonl under {path}"
        )
    listed = "\n  ".join(str(h) for h in hits)
    raise ValueError(f"Several generation files under {path}, pick one:\n  {listed}")


def _pretrained(model_args: str) -> str:
    """The pretrained=... model of an lmms-eval model_args string ("" if none)."""
    for arg in model_args.split(","):
        key, _, value = arg.partition("=")
        if key.strip() == "pretrained":
            value = value.strip()
            # a local checkpoint folder: its name says more than its path
            return Path(value).name if value.startswith(("/", ".")) else value
    return ""


def _first(v: Any) -> Any:
    while isinstance(v, list):  # lmms-eval's resps are lists of lists
        v = v[0] if v else ""
    return v


class Generations:
    """A model's LVBench answers, by question uid.

    Reads LVBench's answer file ({uid: letter}, what scripts/test_acc.py scores),
    lmms-eval logs (<task>.json with a "logs" list, or
    <date>_samples_lvbench.jsonl next to <date>_results.json; each record's "doc"
    is the question), or a list of {"uid", "prediction"} records.
    """

    def __init__(self, path: Path) -> None:
        self.path = find_generation_file(path)
        self.model = ""
        self.answers: dict[str, Answer] = {}
        text = self.path.read_text(encoding="utf-8")
        if self.path.suffix == ".jsonl":
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
            self.model = self._model_from_results_json()
            self._read_records(records)
        else:
            d = json.loads(text)
            if isinstance(d, dict) and isinstance(d.get("logs"), list):
                args = d.get("args") or {}
                self.model = (
                    args.get("log_samples_suffix")
                    or _pretrained(str(args.get("model_args") or ""))
                    or str(args.get("model") or "")
                )
                self._read_records(d["logs"])
            elif isinstance(d, dict):  # LVBench's answer file: uid -> letter
                for uid, a in d.items():
                    if isinstance(a, dict):
                        self._read_records([{"uid": uid, **a}])
                    else:
                        raw = "" if a is None else str(a)
                        self.answers[str(uid).strip()] = Answer(raw, exact=True)
                self.model = self.path.stem
            elif isinstance(d, list):
                self._read_records(d)
            else:
                raise ValueError(f"{self.path} holds no answers")
        self.model = self.model or self.path.parent.name
        self.unmatched: list[str] = []  # uids of no dataset question, after attach

    def _read_records(self, records: list[Any]) -> None:
        for r in records:
            if not isinstance(r, dict):
                continue
            doc = r.get("doc")
            if isinstance(doc, dict):  # lmms-eval
                resps = r.get("filtered_resps") or r.get("resps") or ""
                gt = r.get("target", doc.get("answer"))
            else:  # a plain record: {"uid", "prediction", ...}
                doc = r
                resps = next((r[k] for k in PRED_KEYS if r.get(k) is not None), "")
                gt = r.get("ground_truth", r.get("gt"))
            uid = doc.get("uid")
            if uid is None:
                continue
            raw = _first(resps)
            score = r.get(METRIC)
            args = r.get("arguments")
            prompt = r.get("input") or (
                args[0] if isinstance(args, list) and args else ""
            )
            self.answers[str(uid).strip()] = Answer(
                raw="" if raw is None else str(raw),
                score=float(score) if isinstance(score, (bool, int, float)) else None,
                ground_truth=None if gt is None else str(gt).strip(),
                prompt=str(prompt),
            )

    def _model_from_results_json(self) -> str:
        prefix = self.path.name.split("_samples_")[0]
        results = self.path.with_name(f"{prefix}_results.json")
        if not results.is_file():
            return ""
        d = json.loads(results.read_text(encoding="utf-8"))
        config = d.get("config") or {}
        return str(
            d.get("model_name") or _pretrained(str(config.get("model_args") or ""))
        )


def type_scores(qs: list[Question]) -> dict[str, float]:
    """Accuracy per question type, over the answered questions; a question
    counts for each of its types (as LVBench's compute_accuracy does)."""
    by_type: dict[str, list[float]] = {}
    for q in qs:
        if q.pred is not None:
            for t in q.qtypes:
                by_type.setdefault(t, []).append(q.pred.score)
    return {t: sum(v) / len(v) for t, v in by_type.items()}


def mean_score(qs: list[Question]) -> float | None:
    """Accuracy over the answered questions (LVBench's "Overall")."""
    scores = [q.pred.score for q in qs if q.pred is not None]
    return sum(scores) / len(scores) if scores else None


@dataclass(frozen=True)
class Filter:
    category: str | None = None
    qtype: str | None = None
    coverage: str | None = None  # "seen" / "unseen": model frames in the time ref.
    result: str | None = None  # a Prediction.verdict, or "missing"

    def keep(self, q: Question) -> bool:
        if self.category and q.category != self.category:
            return False
        if self.qtype and self.qtype not in q.qtypes:
            return False
        if self.coverage == "seen" and not q.n_seen:
            return False
        if self.coverage == "unseen" and q.n_seen != 0:
            return False
        if self.result:
            return (q.pred.verdict if q.pred else "missing") == self.result
        return True

    def describe(self) -> str:
        parts = [p for p in (self.category, self.qtype) if p]
        if self.coverage == "seen":
            parts.append("time ref. with model frames")
        elif self.coverage == "unseen":
            parts.append("time ref. without model frames")
        if self.result:
            parts.append(f"model {self.result}")
        return ", ".join(parts)


class Dataset:
    def __init__(
        self,
        root: Path,
        videos_dir: Path | None = None,
        n_sampled: int = N_SAMPLED,
    ) -> None:
        self.path = find_questions_file(root)
        self.videos: dict[str, Video] = {}
        for d in read_records(self.path):
            if isinstance(d.get("qa"), list):  # LVBench: a line per video
                v = Video.from_json(d)
                if v.key in self.videos:
                    self.videos[v.key].questions += v.questions
                else:
                    self.videos[v.key] = v
            else:  # lmms-eval's copy: a row per question
                key = str(d.get("key") or Path(str(d.get("video_path", ""))).stem)
                v = self.videos.setdefault(key, Video(key, str(d.get("type", ""))))
                v.questions.append(Question.from_json(d, key, v.category))
        for v in self.videos.values():
            v.questions.sort(key=question_order)
        self.questions = [q for v in self.videos.values() for q in v.questions]
        if not self.questions:
            raise ValueError(f"No LVBench questions in {self.path}")
        self.by_uid = {q.uid: q for q in self.questions}
        self.videos_dir = videos_dir
        self.files = index_videos(videos_dir, self.videos)
        self.n_sampled = n_sampled
        for v in self.videos.values():
            count_seen(v.questions, v.fps, v.n_frames, n_sampled)
        self.gen: Generations | None = None

    def attach(self, gen: Generations) -> None:
        """Give each question its answer in gen (joined on the uid)."""
        self.gen = gen
        for q in self.questions:
            a = gen.answers.get(q.uid)
            q.pred = None if a is None else make_prediction(q, a)
        gen.unmatched = sorted(
            (u for u in gen.answers if u not in self.by_uid), key=_uid_key
        )

    def video_order(self) -> list[str]:
        """Video keys, by category then in file order."""
        order = list(self.videos)

        def sort_key(k: str) -> tuple[int, int]:
            c = self.videos[k].category
            i = CATEGORIES.index(c) if c in CATEGORIES else len(CATEGORIES)
            return i, order.index(k)

        return sorted(order, key=sort_key)

    def video_questions(self, key: str, flt: Filter | None = None) -> list[Question]:
        v = self.videos.get(key)
        qs = v.questions if v else []
        return [q for q in qs if flt is None or flt.keep(q)]

    def type_counts(self) -> collections.Counter[str]:
        return collections.Counter(t for q in self.questions for t in q.qtypes)

    def category_counts(self) -> collections.Counter[str]:
        return collections.Counter(v.category for v in self.videos.values())

    def video_path(self, key: str) -> Path | None:
        return self.files.get(key)

    def resolve(self, name: str) -> str:
        """A video key from a key, a unique prefix, a YouTube url or a file name."""
        m = _YT_URL_ID.search(name)
        for cand in (name, Path(name).stem, m.group(1) if m else ""):
            if cand in self.videos:
                return cand
        name = Path(name).stem
        hits = sorted(k for k in self.videos if k.startswith(name))
        if len(hits) == 1:
            return hits[0]
        if not hits:
            raise ValueError(f"No video matching '{name}'")
        more = " ..." if len(hits) > 10 else ""
        raise ValueError(f"'{name}' is ambiguous: {', '.join(hits[:10])}{more}")


# --------------------------------------------------------------------------- #
# Text shown in the GUI (pure functions, so they can be tested)
# --------------------------------------------------------------------------- #
@dataclass
class VideoRow:
    key: str
    category: str
    n_questions: int
    n_seen: int | None  # questions with model frames in their time reference
    duration: float | None
    resolution: str
    has_video: bool
    score: float | None = None  # the model's accuracy, with a generation file


def video_rows(ds: Dataset, flt: Filter) -> list[VideoRow]:
    """One row per video with at least one question passing the filter."""
    rows = []
    for key in ds.video_order():
        qs = ds.video_questions(key, flt)
        if not qs:
            continue
        v = ds.videos[key]
        known = [q.n_seen for q in qs if q.n_seen is not None]
        rows.append(  # n_seen: questions with model frames in their time ref.
            VideoRow(
                key=key,
                category=v.category,
                n_questions=len(qs),
                n_seen=sum(n > 0 for n in known) if known else None,
                duration=v.duration,
                resolution=v.resolution(),
                has_video=ds.video_path(key) is not None,
                score=mean_score(qs),
            )
        )
    return rows


def pct(score: float | None, digits: int = 1) -> str:
    """A 0..1 score as a percentage ("-" for none), e.g. "35.7"."""
    return "-" if score is None else f"{100 * score:.{digits}f}"


def fmt_ts(secs: float) -> str:
    """Seconds as MM:SS.s (H:MM:SS.s from an hour on)."""
    secs = round(max(0.0, secs), 1)
    m, s = divmod(secs, 60)
    h, m = divmod(int(m), 60)
    return f"{h}:{m:02d}:{s:04.1f}" if h else f"{m:02d}:{s:04.1f}"


def fmt_hms(secs: float) -> str:
    """Whole seconds as MM:SS (H:MM:SS from an hour on)."""
    h, rem = divmod(int(max(0.0, secs)), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def fmt_dur(secs: float) -> str:
    """A duration in words: "45 s", "4 min 23 s", "1 h 01 min"."""
    s = round(max(0.0, secs))
    if s < 60:
        return f"{s} s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m} min {s:02d} s"
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min"


def position_text(pb: Playback) -> str:
    """Where playback is: time and frame, plus which sampled frame in frame mode."""
    when = f"{fmt_ts(pb.t)} / {fmt_ts(pb.duration)}"
    if pb.frame_mode:
        n = len(pb.sample)
        return f"sampled frame {pb.si + 1}/{n}   (video frame {pb.frame}, {when})"
    return f"{when}   frame {pb.frame}"


def hint_text(pb: Playback) -> str:
    """Where playback is relative to the question's time reference."""
    w = pb.window
    if w is None:
        return ""
    if w[0] <= pb.frame <= w[1]:
        if pb.frame_mode:
            return "in the question's time reference"
        if pb.frame == w[1]:
            return "at the end of the question's time reference"
        return "in the question's time reference: Play stops at its end"
    if not pb.frame_mode:
        return "outside the question's time reference (g: to its start)"
    if frames_in(pb.sample, w):
        return "outside the question's time reference (g: to its first model frame)"
    return "no model frame falls in the question's time reference"


def meta_text(q: Question) -> str:
    types = ", ".join(
        f"{t} ({TYPE_ABBR[t]})" if t in TYPE_ABBR else t for t in q.qtypes
    )
    return f"uid {q.uid}  |  {types or 'no type'}  |  {q.category}"


VERDICT_TAGS = {"right": "model_ok", "wrong": "model_bad"}


def model_cell(q: Question) -> tuple[str, str]:
    """(model column text, row tag) for the question list."""
    p = q.pred
    if p is None:
        return "-", "none"
    if p.verdict == "right":
        return f"{p.parsed or '?'} ✓", "ok"
    return f"{p.parsed or '?'} ✗", "bad"


def seen_cell(q: Question) -> str:
    """The question list's count of model frames in the time reference."""
    if q.n_seen is None:
        return "-" if q.window is None else "?"
    return str(q.n_seen)


def _model_lines(q: Question, p: Prediction, max_raw: int) -> list[tuple[str, str]]:
    said = f"Model answered {p.parsed}" if p.parsed else "Model gave no option letter"
    text = f"{said}: correct" if p.verdict == "right" else f"{said}: wrong"
    if p.verdict == "wrong" and p.parsed:
        text += f" (correct: {q.answer})"
    out = [("\n", ""), (text + "\n", VERDICT_TAGS[p.verdict])]
    raw = " ".join(p.raw.split())
    if raw != p.parsed:
        if len(raw) > max_raw:
            raw = raw[: max_raw - 3] + "..."
        out.append((f"raw output: {raw}\n", "raw"))
    if (p.parsed == q.answer) != (p.verdict == "right"):
        who = {"LVBench": "LVBench's exact match", "lmms-eval": "lmms-eval"}
        note = (
            f"note: {who.get(p.scored_by, p.scored_by)} scored it {p.verdict}, "
            f"but the letter read here is {p.parsed or 'none'}\n"
        )
        out.append((note, "warn"))
    if p.ground_truth is not None and p.ground_truth != q.answer:
        note = (
            f"note: the answer is {p.ground_truth} in the generation file "
            f"but {q.answer} in the dataset\n"
        )
        out.append((note, "warn"))
    return out


def question_lines(
    q: Question, with_model: bool = False, max_raw: int = 300
) -> list[tuple[str, str]]:
    """The question panel as (text, tag) segments; tags pick colours in the GUI.

    Options are tagged "correct" (the answer), "wrong" (a wrong model pick) or
    "option". The model's answer follows if the question has one, or if
    with_model (a generation file is loaded) a note that it has none.
    """
    out = [(q.question.strip() + "\n", "question")]
    p = q.pred
    gt = q.answer.upper()
    picked = p.parsed.upper() if p is not None and p.parsed else None
    for letter, text in q.options:
        marks = []
        if letter == gt:
            marks.append("correct")
        if letter == picked:
            marks.append("model")
        if "correct" in marks:
            sym, tag = "✓", "correct"
        elif marks:
            sym, tag = "✗", "wrong"
        else:
            sym, tag = "", "option"
        suffix = f"   ← {' + '.join(marks)}" if marks else ""
        out.append((f"{sym}\t({letter}) {text}{suffix}\n", tag))
    if not q.options:
        out.append((f"Answer: {q.answer}\n", "answer"))
    elif gt not in {letter for letter, _ in q.options}:
        out.append((f"note: the answer {q.answer!r} is not an option\n", "warn"))
    if p is not None:
        out += _model_lines(q, p, max_raw)
    elif with_model:
        out += [("\n", ""), ("Model: no answer for this question\n", "model_none")]
    return out


def window_lines(
    q: Question, fps: float | None, n_frames: int | None, k: int
) -> list[tuple[str, str]]:
    """The question's time reference, and which of the k model frames fall in it
    (for a video of n_frames at fps, if known)."""
    out = [("Time reference\n", "section")]
    w = q.window
    if w is None:
        ref = q.time_reference
        return out + [(f"{ref!r} is not a time\n" if ref else "none\n", "dim")]
    a, b = w
    text = q.time_reference
    if b - 1 >= 3600:
        text += f"  =  {fmt_hms(a)}-{fmt_hms(b - 1)}"
    out.append((f"{text}  ({fmt_dur(b - a)})\n", "window"))
    if q.start is not None and q.end is not None and q.end < q.start:
        note = (
            f"note: it ends before it starts; read as {fmt_hms(a)}-{fmt_hms(b - 1)}\n"
        )
        out.append((note, "warn"))
    if not fps or not n_frames:
        return out
    span = window_frames(q, fps, n_frames)
    if span is None:
        end = fmt_hms(n_frames / fps)
        return out + [(f"past the end of the video ({end})\n", "warn")]
    sample = sample_frames(n_frames, k)
    idx = frames_in(sample, span)
    if idx:
        which = f"#{idx[0] + 1}" + (f"-#{idx[-1] + 1}" if len(idx) > 1 else "")
        n = (
            f"{len(idx)} of the {k} model frames fall"
            if len(idx) > 1
            else f"1 of the {k} model frames falls"
        )
        return out + [(f"{n} in it: {which}\n", "seen")]
    first, last = span
    i = nearest_frame(sample, span)
    f = sample[i]
    gap = (first - f) / fps if f < first else (f - last) / fps
    side = "before" if f < first else "after"
    text = (
        f"none of the {k} model frames fall in it: the nearest, #{i + 1} at "
        f"{fmt_hms(f / fps)}, is {fmt_dur(gap)} {side} it\n"
    )
    return out + [(text, "unseen")]


def video_lines(
    v: Video, path: Path | None, reader: VideoReader | None, videos_dir: Path | None
) -> list[tuple[str, str]]:
    """The video's info for the question panel."""
    out = [("Video\n", "section")]
    info = [v.category]
    if v.duration:
        info.append(fmt_hms(v.duration))
    if v.fps:
        info.append(f"{v.fps:.4g} fps")
    if v.resolution():
        info.append(v.resolution())
    out.append(("  |  ".join(info) + "\n", "dim"))
    out.append((v.url + "\n", "dim"))
    if path is None:
        out.append((f"no video file for {v.key} under {videos_dir}\n", "warn"))
        return out
    out.append((f"{path}\n", "dim"))
    if reader is not None:
        has = [fmt_hms(reader.n_frames / reader.fps), f"{reader.fps:.4g} fps"]
        if reader.width and reader.height:
            has.append(f"{reader.width}×{reader.height}")
        out.append((f"file: {'  |  '.join(has)}\n", "dim"))
    return out


# --------------------------------------------------------------------------- #
# Playback logic (no GUI, no decoding)
# --------------------------------------------------------------------------- #
class Playback:
    """Playback position (a frame index), pause state and speed.

    In frame mode only the frames in `sample` (what a model gets) are shown:
    seeks snap to the nearest of them, steps and playback go from one to the
    next, and playing shows SLIDE_FPS of them per second (times the speed).
    `window` is the selected question's time reference (first and last frame):
    playing from inside it stops at its end (not in frame mode).
    """

    def __init__(self, fps: float, n_frames: int, n_sampled: int = N_SAMPLED) -> None:
        self.fps = fps if fps > 0 and math.isfinite(fps) else 30.0
        self.n_frames = max(1, int(n_frames))
        self.n_sampled = max(1, n_sampled)
        self.sample = sample_frames(self.n_frames, self.n_sampled)
        self.frame_mode = False
        self.si = 0  # index in sample of the frame shown, in frame mode
        self.frame = 0
        self.paused = True
        self.speed_i = SPEEDS.index(1.0)
        self.window: tuple[int, int] | None = None

    @property
    def t(self) -> float:
        return self.frame / self.fps

    @property
    def duration(self) -> float:
        return self.n_frames / self.fps

    @property
    def speed(self) -> float:
        return SPEEDS[self.speed_i]

    @property
    def rate(self) -> float:
        """Frames shown per second while playing."""
        return (SLIDE_FPS if self.frame_mode else self.fps) * self.speed

    @property
    def at_end(self) -> bool:
        if self.frame_mode:
            return self.si >= len(self.sample) - 1
        return self.frame >= self.n_frames - 1

    def nearest_sample(self, frame: int) -> int:
        """Index in sample of the sampled frame closest to frame (earlier on ties)."""
        i = bisect.bisect_left(self.sample, frame)
        near = [j for j in (i - 1, i) if 0 <= j < len(self.sample)]
        best = min(near, key=lambda j: abs(self.sample[j] - frame))
        return self.sample.index(self.sample[best])  # first of repeated frames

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

    def goto_window(self, span: tuple[int, int] | None) -> None:
        """Make span (a question's time reference) the window and pause at its
        start; in frame mode at its first sampled frame, else the nearest one.
        Without a span, just pause and drop the window."""
        self.window = span
        self.paused = True
        if span is None:
            return
        if self.frame_mode:
            inside = frames_in(self.sample, span)
            self._to_sample(inside[0] if inside else nearest_frame(self.sample, span))
        else:
            self.seek(span[0])

    def skip(self, seconds: float) -> None:
        target = self.frame + round(seconds * self.fps)
        if not self.frame_mode:
            self.seek(target)
            return
        i = self.nearest_sample(min(max(target, 0), self.n_frames - 1))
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

    def play_pause(self) -> None:
        if self.paused and self.at_end:
            self.seek(0)  # at the end: play again from the start
        self.paused = not self.paused

    def advance(self, n: int = 1) -> int:
        """Play forward up to n (sampled) frames, pausing at the end, or at the
        end of the window when playing inside it."""
        if self.paused or n < 1:
            return self.frame
        if self.frame_mode:
            self._to_sample(self.si + n)
        else:
            target = self.frame + n
            w = self.window
            if w is not None and w[0] <= self.frame < w[1] <= target:
                target = w[1]
                self.paused = True
            self.seek(target)
        if self.at_end:
            self.paused = True
        return self.frame

    def end_at(self, last_frame: int) -> None:
        """The decoder ran out before the reported frame count: shorten the video."""
        self.n_frames = max(1, last_frame + 1)
        self.sample = sample_frames(self.n_frames, self.n_sampled)
        self.frame = min(self.frame, self.n_frames - 1)
        if self.frame_mode:
            self._to_sample(self.nearest_sample(self.frame))
        self.paused = True

    def faster(self) -> None:
        self.speed_i = min(self.speed_i + 1, len(SPEEDS) - 1)

    def slower(self) -> None:
        self.speed_i = max(self.speed_i - 1, 0)


# --------------------------------------------------------------------------- #
# Video decoding (as in vsi-bench/inspect_vsibench.py)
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
        self.fps = fps if fps and math.isfinite(fps) and fps > 0 else 30.0
        self.n_frames = max(1, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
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
GREEN, RED, AMBER, GREY = "#1a7f37", "#cf222e", "#9a6700", "#8c959f"
ALL = "all"


class App:
    """Tk front end: a video list, and a player with the question panel."""

    SKIP_S = 10.0
    BIG_SKIP_S = 60.0
    PANEL_W = 520
    POLL_MS = 40  # timer period while paused

    def __init__(
        self,
        root: tk.Tk | tk.Toplevel,
        ds: Dataset,
        flt: Filter | None = None,
        frame_mode: bool = False,
    ) -> None:
        self.root, self.ds = root, ds
        self.flt = flt or Filter()
        self.frame_mode = frame_mode  # kept from video to video
        self.k = ds.n_sampled
        self.rows: list[VideoRow] = []
        self.key: str | None = None  # the open video, while the player shows
        self.questions: list[Question] = []  # its questions passing the filter
        self.q_index: int | None = None  # the question in the panel
        self.pb: Playback | None = None  # None: no video file for the open video
        self.reader: VideoReader | None = None
        self.video_msg = ""  # why there is no video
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
    def _set_title(self, key: str | None = None) -> None:
        parts = ["LVBench"]
        if self.ds.gen is not None:
            parts.append(self.ds.gen.model)
        if key is not None:
            parts.append(key)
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
            "<comma>": lambda: self.step_frames(-1),
            "<period>": lambda: self.step_frames(1),
            "<Home>": self.restart,
            "<bracketleft>": self.slower,
            "<bracketright>": self.faster,
            "<KeyPress-p>": lambda: self.browse(-1),
            "<KeyPress-n>": lambda: self.browse(1),
            "<Up>": lambda: self.browse(-1),
            "<Down>": lambda: self.browse(1),
            "<Prior>": lambda: self.next_video(-1),
            "<Next>": lambda: self.next_video(1),
            "<KeyPress-f>": self.toggle_frame_mode,
            "<KeyPress-g>": self.goto_window,
            "<Escape>": self.close_video,
        }
        for seq, fn in self.keys.items():
            self.root.bind(seq, self._key_handler(fn))

    def _key_handler(self, fn: Callable[[], None]) -> Callable[[tk.Event], str | None]:
        return lambda _e: self._on_key(fn)

    def _on_key(self, fn: Callable[[], None]) -> str | None:
        if self.key is None:  # video list: let the list handle its keys
            return None
        fn()
        return "break"

    def _build_picker(self) -> ttk.Frame:
        ds = self.ds
        f = ttk.Frame(self.root, padding=12)
        ttk.Label(f, text="LVBench", style="Title.TLabel").pack(anchor="w")
        hours = sum(v.duration or 0 for v in ds.videos.values()) / 3600
        info = (
            f"{ds.path}   |   {len(ds.videos)} videos ({hours:.0f} h), "
            f"{len(ds.questions)} questions   |   video files found for "
            f"{len(ds.files)}"
        )
        if not ds.files:
            info += f" (none under {ds.videos_dir}: use --videos)"
        ttk.Label(f, text=info, style="Small.TLabel").pack(anchor="w", pady=(2, 0))
        gen = ds.gen
        if gen is not None:
            qs = ds.questions
            n = sum(q.pred is not None for q in qs)
            text = f"model {gen.model}   |   answers to {n}/{len(qs)} questions"
            if gen.unmatched:
                text += f" ({len(gen.unmatched)} more match no question)"
            text += f"   |   accuracy {pct(mean_score(qs))}"
            scores = type_scores(qs)
            per = [
                f"{TYPE_ABBR[t]} {pct(scores[t])}"
                for t in QUESTION_TYPES
                if t in scores
            ]
            if per:
                text += f"   ({', '.join(per)})"
            ttk.Label(f, text=text, font=self.f_bold).pack(anchor="w", pady=(6, 0))
            ttk.Label(f, text=str(gen.path), style="Small.TLabel").pack(anchor="w")
        ttk.Frame(f, height=8).pack()

        bar = ttk.Frame(f)
        bar.pack(fill="x", pady=(0, 6))
        counts = ds.type_counts()
        scores = type_scores(ds.questions)
        types = [t for t in QUESTION_TYPES if t in counts]
        types += sorted(t for t in counts if t not in QUESTION_TYPES)

        def type_label(t: str) -> str:
            label = f"{t} ({counts[t]})"
            return f"{label}  {pct(scores[t])}" if t in scores else label

        cats = ds.category_counts()
        cat_order = [c for c in CATEGORIES if c in cats]
        cat_order += sorted(c for c in cats if c not in CATEGORIES)
        self._choices: dict[str, dict[str, str | None]] = {
            "category": {ALL: None, **{f"{c} ({cats[c]})": c for c in cat_order}},
            "type": {ALL: None, **{type_label(t): t for t in types}},
            "time ref.": {
                ALL: None,
                f"has some of the {self.k} model frames": "seen",
                f"has none of the {self.k} model frames": "unseen",
            },
        }
        boxes = [("category", 16), ("type", 36), ("time ref.", 30)]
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
            if name == "time ref." and all(q.n_seen is None for q in ds.questions):
                box.configure(state="disabled")  # no fps / duration to count with
            box.pack(side="left", padx=(0, 14))
            box.bind("<<ComboboxSelected>>", lambda _e: self._on_filter())
            self._vars[name] = var
        self.count_lbl = ttk.Label(bar, style="Small.TLabel")
        self.count_lbl.pack(side="right")

        ttk.Label(
            f, text="Double-click a video, or select it and press Enter, to open it."
        ).pack(anchor="w", pady=(0, 6))
        # packed before the list, so a short window shrinks the list, not this
        ttk.Button(f, text="Open selected video", command=self._open_selected).pack(
            side="bottom", anchor="e", pady=(8, 0)
        )
        body = ttk.Frame(f)
        body.pack(fill="both", expand=True)
        cols: tuple[str, ...] = (
            "category",
            "questions",
            f"seen @{self.k}f",
            "length",
            "resolution",
            "video",
        )
        if gen is not None:
            cols += ("model %",)
        tree = ttk.Treeview(
            body, columns=cols, show="tree headings", selectmode="browse"
        )
        tree.heading("#0", text="video")
        tree.column("#0", width=180, stretch=True)
        for col in cols:
            tree.heading(col, text=col)
            tree.column(col, width=100, anchor="center", stretch=False)
        tree.tag_configure("missing", foreground=GREY)
        sb = ttk.Scrollbar(body, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        tree.bind("<Double-1>", lambda _e: self._open_selected())
        tree.bind("<Return>", lambda _e: self._open_selected())
        self.picker_tree = tree
        return f

    def _build_player(self) -> ttk.Frame:
        assert self.key is not None
        key, pb = self.key, self.pb
        v = self.ds.videos[key]
        f = ttk.Frame(self.root, padding=8)
        f.columnconfigure(0, weight=1)
        f.rowconfigure(0, weight=1)

        # -- left: video, timeline, controls
        left = ttk.Frame(f)
        left.grid(row=0, column=0, sticky="nsew")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        top = ttk.Frame(left)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        ttk.Button(
            top, text="◀ Videos (Esc)", command=self.close_video, takefocus=False
        ).pack(side="left")
        ttk.Label(top, text=f"  {key}", style="Header.TLabel").pack(side="left")
        n_all = len(self.ds.video_questions(key))
        info = f"   {v.category}"
        if v.duration:
            info += f"   |   {fmt_hms(v.duration)}"
        info += f"   |   {len(self.questions)}"
        if len(self.questions) < n_all:
            info += f" of {n_all} questions ({self.flt.describe()})"
        else:
            info += " questions"
        if self.ds.gen is not None:
            info += f"   |   model {pct(mean_score(self.questions), 0)}%"
        ttk.Label(top, text=info, style="Small.TLabel").pack(side="left")
        ttk.Button(
            top,
            text="Next video ▶",
            command=lambda: self.next_video(1),
            takefocus=False,
        ).pack(side="right")
        ttk.Button(
            top,
            text="◀ Previous video",
            command=lambda: self.next_video(-1),
            takefocus=False,
        ).pack(side="right", padx=4)

        self.video = tk.Canvas(
            left, width=960, height=540, bg="black", highlightthickness=0
        )
        self.video.grid(row=1, column=0, sticky="nsew")
        self._img = self.video.create_image(480, 270, anchor="center")
        self._msg = self.video.create_text(
            480, 270, text=self.video_msg, fill="#d0d7de", font=self.f_body, width=700
        )
        self.video.bind("<Configure>", lambda _e: self._redisplay())

        self.timeline = tk.Canvas(
            left, height=40, bg="#f6f8fa", highlightthickness=0, cursor="hand2"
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
        btn(f"« {self.SKIP_S:g} s", lambda: self.skip(-self.SKIP_S), width=6)
        btn("‹ frame", lambda: self.step_frames(-1), width=7)
        self.play_btn = btn("▶ Play", self.play_pause, width=9)
        btn("frame ›", lambda: self.step_frames(1), width=7)
        btn(f"{self.SKIP_S:g} s »", lambda: self.skip(self.SKIP_S), width=6)
        btn("⤒ Time ref. (g)", self.goto_window, width=15)
        ttk.Label(ctl, text="  speed").pack(side="left")
        btn("−", self.slower, width=3)
        self.speed_lbl = ttk.Label(ctl, width=5, anchor="center", font=self.f_bold)
        self.speed_lbl.pack(side="left")
        btn("+", self.faster, width=3)
        self.frame_var = tk.BooleanVar(master=self.root, value=self.frame_mode)
        self.frame_check = ttk.Checkbutton(
            ctl,
            text=f"only the {self.k} model frames (f)",
            variable=self.frame_var,
            command=lambda: self.set_frame_mode(self.frame_var.get()),
            takefocus=False,
        )
        self.frame_check.pack(side="left", padx=(14, 0))
        buttons.append(self.frame_check)
        status = ttk.Frame(left)
        status.grid(row=4, column=0, sticky="ew", pady=(4, 0))
        self.time_lbl = ttk.Label(status, font=self.f_body)
        self.time_lbl.pack(side="left")
        self.hint_lbl = ttk.Label(status, foreground=AMBER)
        self.hint_lbl.pack(side="right")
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

        tf = ttk.Frame(right)
        tf.grid(row=2, column=0, sticky="nsew")
        self.text = tk.Text(
            tf,
            wrap="word",
            font=self.f_body,
            relief="flat",
            padx=8,
            pady=8,
            bg="white",
            cursor="arrow",
            takefocus=False,
            height=14,
            tabs=("26p",),
        )
        tsb = ttk.Scrollbar(tf, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=tsb.set)
        tsb.pack(side="right", fill="y")  # first, so the text can't squeeze it out
        self.text.pack(side="left", fill="both", expand=True)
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
        self.text.tag_configure("answer", foreground=GREEN, font=self.f_bold)
        self.text.tag_configure(
            "wrong", foreground="#82071e", background="#ffebe9", **opt
        )
        self.text.tag_configure("model_ok", foreground=GREEN, font=self.f_bold)
        self.text.tag_configure("model_bad", foreground=RED, font=self.f_bold)
        self.text.tag_configure("model_none", foreground=GREY, font=self.f_bold)
        self.text.tag_configure("raw", foreground="#57606a")
        self.text.tag_configure("warn", foreground=AMBER)
        self.text.tag_configure(
            "section", font=self.f_bold, foreground="#57606a", spacing1=14
        )
        self.text.tag_configure("window", font=self.f_bold, spacing1=2)
        self.text.tag_configure("seen", foreground=GREEN, spacing1=2)
        self.text.tag_configure("unseen", foreground=AMBER, spacing1=2)
        self.text.tag_configure("dim", foreground="#57606a", spacing1=2)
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
        widths = {"time": 56, "types": 64, "answer": 60, f"@{self.k}f": 44}
        if with_model:
            widths["model"] = 50
        cols = (*widths, "question")
        qt = ttk.Treeview(
            qf, columns=cols, show="tree headings", selectmode="browse", takefocus=False
        )
        qt.heading("#0", text="#")
        qt.column("#0", width=36, stretch=False, anchor="e")
        for col, w in widths.items():
            qt.heading(col, text=col)
            qt.column(col, width=w, stretch=False, anchor="center")
        qt.heading("question", text="question", anchor="w")
        qt.column("question", width=200, stretch=True)
        for i, q in enumerate(self.questions):
            model, tag = model_cell(q)
            values = (
                fmt_hms(q.window[0]) if q.window else "-",
                q.types_text(),
                q.answer,
                seen_cell(q),
                *((model,) if with_model else ()),
                " ".join(q.question.split()),
            )
            tags = (tag,) if with_model else ()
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

    # ---- video list ------------------------------------------------------- #
    def set_filter(self, flt: Filter) -> None:
        """Show the videos with questions passing flt (and select it in the bar)."""
        self.flt = flt
        for name, value in (
            ("category", flt.category),
            ("type", flt.qtype),
            ("time ref.", flt.coverage),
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

        self.flt = Filter(
            chosen("category"), chosen("type"), chosen("time ref."), chosen("model")
        )
        self.refresh_rows()
        self.picker_tree.focus_set()

    def refresh_rows(self) -> None:
        self.rows = video_rows(self.ds, self.flt)
        tree = self.picker_tree
        selected = list(tree.selection())
        tree.delete(*tree.get_children())
        for r in self.rows:
            tree.insert(
                "",
                "end",
                iid=r.key,
                text=r.key,
                values=(
                    r.category,
                    r.n_questions,
                    "-" if r.n_seen is None else r.n_seen,
                    "-" if r.duration is None else fmt_hms(r.duration),
                    r.resolution or "-",
                    "ok" if r.has_video else "missing",
                )
                + ((pct(r.score, 0),) if self.ds.gen is not None else ()),
                tags=() if r.has_video else ("missing",),
            )
        keep = [s for s in selected if tree.exists(s)]
        if keep or self.rows:
            self._select_row(keep[0] if keep else self.rows[0].key)
        n = sum(r.n_questions for r in self.rows)
        text = f"{len(self.rows)} videos, {n} questions"
        if self.ds.gen is not None:
            shown = [q for q in self.ds.questions if self.flt.keep(q)]
            text += f", accuracy {pct(mean_score(shown))}"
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
            self.open_video(sel[0])

    # ---- screens ---------------------------------------------------------- #
    def open_video(self, key: str, uid: str | None = None) -> None:
        """Show the player for a video (just its questions if it has no file),
        with question uid selected (else the first)."""
        path = self.ds.video_path(key)
        reader, msg = None, ""
        if path is None:
            msg = f"No video file for {key} under\n{self.ds.videos_dir}"
        else:
            try:
                reader = VideoReader(path)
            except RuntimeError as e:
                msg = str(e)
        self.close_video()
        self.key, self.reader, self.video_msg = key, reader, msg
        self.pb = None
        if reader is not None:
            # the file's frame count is what a model's loader samples from
            v = self.ds.videos[key]
            count_seen(v.questions, reader.fps, reader.n_frames, self.k)
            self.pb = Playback(reader.fps, reader.n_frames, self.k)
            self.pb.set_frame_mode(self.frame_mode)
        self.questions = self.ds.video_questions(key, self.flt)
        uids = [q.uid for q in self.questions]
        self.q_index = (uids.index(uid) if uid in uids else 0) if uids else None
        self.picker.pack_forget()
        self.player = self._build_player()
        self.player.pack(fill="both", expand=True)
        self._set_title(key)
        self.root.focus_set()  # keys go to the player, not the hidden video list
        self.root.update_idletasks()
        self._update_panel()
        self.goto_window()  # renders
        if self.pb is not None:
            self._after = self.root.after(self.POLL_MS, self._tick)

    def close_video(self) -> None:
        if self._after is not None:
            self.root.after_cancel(self._after)
            self._after = None
        if self.reader is not None:
            self.reader.close()
            self.reader = None
        key = self.key
        self.key, self.pb, self._photo = None, None, None
        self.questions, self.q_index = [], None
        if self.player is not None:
            self.player.destroy()
            self.player = None
        if not self.picker.winfo_ismapped():
            self.picker.pack(fill="both", expand=True)
        self._set_title()
        if key is not None:
            self.refresh_rows()  # its seen counts may have changed with its file
            self._select_row(key)
        self.picker_tree.focus_set()

    def next_video(self, delta: int) -> None:
        """Open the video delta rows away in the video list."""
        ids = [r.key for r in self.rows]
        if self.key is None or not ids:
            return
        if self.key in ids:
            i = ids.index(self.key) + delta
        else:
            i = 0 if delta > 0 else len(ids) - 1
        if 0 <= i < len(ids):
            self.open_video(ids[i])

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

    def faster(self) -> None:
        self._act(Playback.faster)

    def slower(self) -> None:
        self._act(Playback.slower)

    def set_frame_mode(self, on: bool) -> None:
        """Show only the sampled frames a model gets (on), or the whole video."""
        self.frame_mode = on
        if self.key is not None and self.frame_var.get() != on:
            self.frame_var.set(on)
        self._last, self._acc = time.perf_counter(), 0.0  # the frame rate changes
        self._act(lambda pb: pb.set_frame_mode(on))

    def toggle_frame_mode(self) -> None:
        self.set_frame_mode(not self.frame_mode)

    def goto_window(self) -> None:
        """Pause at the start of the selected question's time reference."""
        q = self.questions[self.q_index] if self.q_index is not None else None
        self._act(
            lambda pb: pb.goto_window(
                None if q is None else window_frames(q, pb.fps, pb.n_frames)
            )
        )

    def advance(self, n: int = 1) -> None:
        """Play forward n frames (the timer calls this while playing)."""
        self._act(lambda pb: pb.advance(n))

    def browse(self, delta: int) -> None:
        if self.q_index is not None:
            self.select(self.q_index + delta)

    def select(self, i: int) -> None:
        """Show question i in the panel, and pause at its time reference."""
        if not self.questions:
            return
        i = min(max(i, 0), len(self.questions) - 1)
        if i != self.q_index:
            self.q_index = i
            self._update_panel()
            self.goto_window()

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
        """Draw the video frame, timeline and playback labels."""
        if self.key is None:
            return
        pb, reader = self.pb, self.reader
        if pb is not None and reader is not None:
            frame = reader.read(pb.frame)
            while frame is None and pb.frame > 0:  # frame count was too high
                pb.end_at(pb.frame - 1)
                frame = reader.read(pb.frame)
            if frame is not None:
                self._show_frame(frame)
            self.play_btn.configure(text="⏸ Pause" if not pb.paused else "▶ Play")
            self.speed_lbl.configure(text=f"{pb.speed:g}x")
            self.time_lbl.configure(text=position_text(pb))
            self.hint_lbl.configure(text=hint_text(pb))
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
        if self.reader is not None and self.reader.frame is not None:
            self._show_frame(self.reader.frame)
        w, h = self._canvas_size(self.video)
        self.video.coords(self._msg, w // 2, h // 2)

    def _update_panel(self) -> None:
        """Show the current question, its time reference and the video's info."""
        assert self.key is not None
        v = self.ds.videos[self.key]
        pb, reader = self.pb, self.reader
        fps = pb.fps if pb else v.fps
        n_frames = pb.n_frames if pb else v.n_frames
        i = self.q_index
        if i is None:
            text = "No questions for this video"
            if self.flt != Filter():
                text += f" ({self.flt.describe()})"
            self.q_header.configure(text=text, foreground=GREY)
            self.q_meta.configure(text="")
            lines: list[tuple[str, str]] = []
        else:
            q = self.questions[i]
            self.q_header.configure(
                text=f"Question {i + 1}/{len(self.questions)}", foreground=""
            )
            self.q_meta.configure(text=meta_text(q))
            lines = question_lines(q, with_model=self.ds.gen is not None)
            lines += window_lines(q, fps, n_frames, self.k)
        lines += video_lines(
            v, self.ds.video_path(self.key), reader, self.ds.videos_dir
        )
        t = self.text
        t.configure(state="normal")
        t.delete("1.0", "end")
        for text, tag in lines:
            t.insert("end", text, tag)
        t.configure(state="disabled")
        if i is not None:
            iid = str(i)
            if self.qtree.selection() != (iid,):
                self.qtree.selection_set(iid)
            self.qtree.see(iid)

    def _draw_timeline(self) -> None:
        if self.key is None:
            return
        c = self.timeline
        c.delete("all")
        w, h = self._canvas_size(c)
        x0, x1 = 8, w - 8
        band0, band1 = 3, 11  # the questions' time references
        y0, y1 = 15, h - 7  # the playback bar
        self._tl_x = (x0, x1)
        c.create_rectangle(x0, y0, x1, y1, fill="#d0d7de", outline="")
        pb = self.pb
        if pb is None:
            return
        last = max(1, pb.n_frames - 1)

        def X(frame: float) -> float:
            return x0 + (x1 - x0) * frame / last

        x = X(pb.frame)
        c.create_rectangle(x0, y0, x, y1, fill="#afb8c1", outline="")
        current = self.questions[self.q_index] if self.q_index is not None else None
        for q in self.questions:
            span = window_frames(q, pb.fps, pb.n_frames)
            if span is None or q is current:
                continue
            a, b = X(span[0]), max(X(span[1]), X(span[0]) + 2)
            c.create_rectangle(a, band0, b, band1, fill="#54aeff", outline="")
        span = None if current is None else window_frames(current, pb.fps, pb.n_frames)
        if span is not None:
            a, b = X(span[0]), max(X(span[1]), X(span[0]) + 2)
            c.create_rectangle(a, band0 - 2, b, band1 + 1, fill="#bf8700", outline="")
            c.create_rectangle(a, y0, b, y1, outline="#bf8700", width=2)
        if pb.frame_mode:  # a tick per sampled frame
            for f in set(pb.sample):
                c.create_line(X(f), y0 - 3, X(f), y1 + 3, fill="#0969da", width=1)
        c.create_line(x, y0 - 4, x, y1 + 4, fill="#24292f", width=2)


# --------------------------------------------------------------------------- #
def qtype_arg(s: str) -> str:
    """A question type from its name or abbreviation (ER, EU, KIR, TG, Rea, Sum)."""
    name = s.strip().lower().replace("_", " ")
    for t, abbr in TYPE_ABBR.items():
        if name in (t, abbr.lower()):
            return t
    known = ", ".join(f"{abbr} ({t})" for t, abbr in TYPE_ABBR.items())
    raise argparse.ArgumentTypeError(f"unknown question type {s!r}; one of {known}")


def positive_int(s: str) -> int:
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {n}")
    return n


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "gen",
        nargs="?",
        type=Path,
        help=(
            "model answers to show: LVBench's answer file ({uid: letter}), an "
            "lmms-eval lvbench.json or *_samples_lvbench.jsonl, or a run folder "
            "holding one"
        ),
    )
    ap.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help=f"folder with {META_FILE}, or the questions file (default: {DEFAULT_ROOT})",
    )
    ap.add_argument(
        "--videos",
        type=Path,
        default=DEFAULT_VIDEOS,
        help=f"folder searched for the videos (default: {DEFAULT_VIDEOS})",
    )
    ap.add_argument("--video", help="open this video directly (key or unique prefix)")
    ap.add_argument("--uid", help="open the video of this question, at the question")
    ap.add_argument(
        "--category", choices=CATEGORIES, help="only videos of this category"
    )
    ap.add_argument(
        "--type",
        dest="qtype",
        type=qtype_arg,
        help="only questions of this type: a name or ER, EU, KIR, TG, Rea, Sum",
    )
    ap.add_argument(
        "--window",
        choices=COVERAGE,
        help="only questions whose time reference holds some (seen) or none "
        "(unseen) of the model frames",
    )
    ap.add_argument(
        "--result",
        choices=RESULTS,
        help="with generations: only questions the model got right / wrong, or "
        "has no answer for",
    )
    ap.add_argument(
        "--frame-mode",
        action="store_true",
        help="start showing only the frames a model gets (toggle with f)",
    )
    ap.add_argument(
        "--frames",
        type=positive_int,
        default=N_SAMPLED,
        help=f"frames per video a model gets (default: {N_SAMPLED})",
    )
    return ap.parse_args(argv)


def load(args: argparse.Namespace) -> tuple[Dataset, Filter, str | None, str | None]:
    """The dataset, the initial filter, and the video and question to open."""
    ds = Dataset(args.root, args.videos, args.frames)
    if args.gen is not None:
        gen = Generations(args.gen)
        ds.attach(gen)
        if not any(q.pred for q in ds.questions):
            raise ValueError(f"None of the answers in {gen.path} match a question uid")
    elif args.result:
        raise ValueError("--result needs a generation file")
    flt = Filter(args.category, args.qtype, args.window, args.result)
    key = ds.resolve(args.video) if args.video else None
    uid = None
    if args.uid is not None:
        uid = str(args.uid).strip()
        q = ds.by_uid.get(uid)
        if q is None:
            raise ValueError(f"No question with uid {uid}")
        if key is not None and key != q.key:
            raise ValueError(f"Question {uid} is about video {q.key}, not {key}")
        if not flt.keep(q):
            raise ValueError(
                f"Question {uid} does not pass the filter ({flt.describe()})"
            )
        key = q.key
    return ds, flt, key, uid


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        ds, flt, key, uid = load(args)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))
    if sys.platform == "win32":  # sharp text on high-DPI screens
        try:
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)  # type: ignore[attr-defined]
        except (AttributeError, OSError):
            pass
    root = tk.Tk()
    app = App(root, ds, flt, frame_mode=args.frame_mode)
    if key is not None:
        app.open_video(key, uid)
    root.mainloop()


if __name__ == "__main__":
    main()
