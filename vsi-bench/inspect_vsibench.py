#!/usr/bin/env python
"""Browse the VSI-Bench questions next to their videos.

Usage example:
    python ./vsi-bench/inspect_vsibench.py
    python ./vsi-bench/inspect_vsibench.py --scene scene0251_00
    python ./vsi-bench/inspect_vsibench.py --type route_planning --subset debiased
    python ./vsi-bench/inspect_vsibench.py vsi-bench/runs/<run> --result wrong

--root is the VSI-Bench dataset (https://huggingface.co/datasets/nyu-visionx/VSI-Bench),
downloaded with `hf download nyu-visionx/VSI-Bench --repo-type dataset --local-dir
<root>` and its three zips extracted in place (`unzip <name>.zip`, or
`tar -xf <name>.zip` on Windows):

    <root>/
        test.jsonl                     # the 5130 questions, one json object per line
        pruned_ids.txt                 # ids left out of VSI-Bench-Debiased (optional)
        arkitscenes/<scene_name>.mp4   # from arkitscenes.zip
        scannet/<scene_name>.mp4       # from scannet.zip
        scannetpp/<scene_name>.mp4     # from scannetpp.zip

Only test.jsonl is required: scenes whose video is missing can still be browsed.
--meta is the per-scene meta info released with thinking-in-space
(data/meta_info/*_meta_info_val.json); room sizes and object counts from it are
shown when it is found.

The window first lists the scenes with their question counts, filtered by source
dataset, question type and subset (full set, VSI-Bench-Debiased, or the
questions Debiased left out). Double-click one (or --scene) to play its video
next to its questions: the selected question with its options and the correct
one highlighted, or its numerical answer. VSI-Bench questions are about the
whole video and have no timestamps, so playback does not stop at them.

Generations: pass an lmms-eval vsibench log (or the run folder holding it) to
show a model's answers. Both lmms-eval formats work: <task>.json with a "logs"
list (thinking-in-space's lmms-eval) and <date>_samples_vsibench.jsonl
(newer lmms-eval; the model name comes from the <date>_results.json beside it).
Answers are joined to questions on their id. The scene list then shows the
model's score per scene and lmms-eval's overall score (the mean over question
types; rel. direction easy/medium/hard count as one) for the current filter,
which can also pick the questions the model got right, partly right (numerical
answers: mean relative accuracy, MRA, between 0 and 1), wrong, or has no answer
for. The question panel marks the option it picked or shows its number and MRA,
with its raw output when lmms-eval scored only part of it (the first word).

Frame mode (f, or --frame-mode) shows only the frames a model is given: the 32
evenly spaced frames, first to last, that lmms-eval's video loaders pick
(`np.linspace(0, n_frames - 1, 32, dtype=int)`; change the count with
--frames). The timeline marks them, seeks snap to the nearest one, the frame
and skip controls move between them, and Play shows them as a slideshow of 2
per second (times the speed).

Controls (buttons, or keys)
---------------------------
    space            play / pause
    f                frame mode on / off
    <- / ->          back / forward 5 s   (shift: 30 s)
    , / .            one frame back / forward (pauses); a sampled frame in
                     frame mode
    Home             back to the start
    [ / ]            slower / faster (0.25x .. 8x)
    p / n, up / dn   previous / next question; clicking a row does the same
    PgUp / PgDn      previous / next scene of the list
    click timeline   seek
    Esc              back to the scene list

Needs OpenCV (pip install opencv-python) and Tk (part of most Python installs).
"""

from __future__ import annotations

import argparse
import bisect
import collections
import json
import math
import re
import sys
import time
import tkinter as tk
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import font as tkfont
from tkinter import ttk
from typing import Any

GIT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = GIT_DIR / "thinking-in-space" / "data" / "VSI-Bench"
DEFAULT_META = GIT_DIR / "thinking-in-space" / "data" / "meta_info"

SOURCES = ("arkitscenes", "scannet", "scannetpp")
SUBSETS = ("full", "debiased", "pruned")

# Question types as lmms-eval's vsibench task splits them: numerical answers
# (scored by mean relative accuracy) and multiple choice (scored by accuracy).
NA_TYPES = (
    "object_counting",
    "object_abs_distance",
    "object_size_estimation",
    "room_size_estimation",
)
MCA_TYPES = (
    "object_rel_distance",
    "object_rel_direction_easy",
    "object_rel_direction_medium",
    "object_rel_direction_hard",
    "route_planning",
    "obj_appearance_order",
)
QUESTION_TYPES = NA_TYPES + MCA_TYPES  # the order of the paper's tables
TYPE_LABELS = {
    "object_counting": "Obj. Count",
    "object_abs_distance": "Abs. Dist.",
    "object_size_estimation": "Obj. Size",
    "room_size_estimation": "Room Size",
    "object_rel_distance": "Rel. Dist.",
    "object_rel_direction_easy": "Rel. Dir. easy",
    "object_rel_direction_medium": "Rel. Dir. med.",
    "object_rel_direction_hard": "Rel. Dir. hard",
    "route_planning": "Route Plan",
    "obj_appearance_order": "Appr. Order",
}
UNITS = {
    "object_abs_distance": "m",
    "object_size_estimation": "cm",
    "room_size_estimation": "m²",
}

SPEEDS = (0.25, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0)
N_SAMPLED = 32  # frames per video in thinking-in-space's evaluate_all_in_one.sh
SLIDE_FPS = 2.0  # sampled frames shown per second when playing in frame mode


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
_OPTION = re.compile(r"\s*([A-Z])\s*[.)]\s*(.*)", re.DOTALL)


@dataclass
class Question:
    id: int
    source: str  # "dataset" in test.jsonl: arkitscenes / scannet / scannetpp
    scene: str
    qtype: str
    question: str
    options: list[str]  # "A. left", ...; empty for numerical answers
    ground_truth: str  # an option letter, or a number
    pruned: bool | None = None  # left out of VSI-Bench-Debiased (None: unknown)
    pred: Prediction | None = None  # the model's answer, with a generation file

    @classmethod
    def from_json(cls, d: dict[str, Any], pruned_ids: set[int] | None) -> Question:
        qid = int(d["id"])
        if "pruned" in d:  # the parquet files carry it as a column
            pruned: bool | None = bool(d["pruned"])
        else:
            pruned = None if pruned_ids is None else qid in pruned_ids
        return cls(
            id=qid,
            source=str(d.get("dataset", "")),
            scene=str(d.get("scene_name", "")),
            qtype=str(d.get("question_type", "")),
            question=str(d.get("question", "")),
            options=[str(o) for o in d.get("options") or []],
            ground_truth=str(d.get("ground_truth", "")).strip(),
            pruned=pruned,
        )

    @property
    def is_mca(self) -> bool:
        """Multiple choice, else a numerical answer."""
        if self.qtype in MCA_TYPES:
            return True
        if self.qtype in NA_TYPES:
            return False
        return bool(self.options)

    @property
    def subset(self) -> str:
        """Whether VSI-Bench-Debiased kept it: "debiased", "pruned" or "" (unknown)."""
        if self.pruned is None:
            return ""
        return "pruned" if self.pruned else "debiased"

    def option_items(self) -> list[tuple[str, str]]:
        """(letter, text) per option; the letter is "" if the option has none."""
        out = []
        for o in self.options:
            m = _OPTION.fullmatch(o)
            out.append((m.group(1), m.group(2).strip()) if m else ("", o.strip()))
        return out

    def answer_text(self) -> str:
        """The ground truth with its unit, e.g. "B", "4", "2.9 m"."""
        unit = "" if self.is_mca else UNITS.get(self.qtype, "")
        return f"{self.ground_truth} {unit}" if unit else self.ground_truth


def question_order(q: Question) -> tuple[int, int]:
    """Sort key: question type (in QUESTION_TYPES order), then id."""
    i = QUESTION_TYPES.index(q.qtype) if q.qtype in QUESTION_TYPES else 99
    return i, q.id


# --------------------------------------------------------------------------- #
# Generations (model answers from an lmms-eval run)
# --------------------------------------------------------------------------- #
METRICS = ("accuracy", "MRA:.5:.95:.05")  # vsibench's per-question score keys
RESULTS = ("right", "partial", "wrong", "missing")  # Prediction.verdict, or none


def parse_answer(raw: str) -> str:
    """What lmms-eval's vsibench task scores: the first word, minus a final "."."""
    return raw.split(" ")[0].rstrip(".").strip()


def _to_float(s: str) -> float | None:
    try:
        return float(s)
    except ValueError:
        return None


def mra(pred: float, gt: float) -> float:
    """Mean relative accuracy, as lmms-eval's vsibench computes it.

    The share of thresholds c in .50, .55, ..., .95 with |pred - gt| / gt <= 1 - c.
    The thresholds repeat np.linspace's arithmetic, because answers often land
    exactly on one (3 for 4 is a relative error of exactly 0.25).
    """
    if gt == 0:
        return float(pred == 0)
    step = (0.95 - 0.5) / 9
    thresholds = [i * step + 0.5 for i in range(9)] + [0.95]
    rel = abs(pred - gt) / gt
    return sum(rel <= 1 - c for c in thresholds) / len(thresholds)


def score_answer(q: Question, parsed: str) -> float:
    """lmms-eval's score: exact match for multiple choice, MRA for numbers."""
    if q.is_mca:
        return float(parsed.lower() == q.ground_truth.lower())
    p, gt = _to_float(parsed), _to_float(q.ground_truth)
    return 0.0 if p is None or gt is None else mra(p, gt)


@dataclass
class Prediction:
    raw: str  # the model's output
    parsed: str  # the part lmms-eval scored (parse_answer)
    score: float | None  # accuracy 0/1 (multiple choice) or MRA 0..1 (numbers)
    ground_truth: str | None = None  # as the generation file has it
    prompt: str = ""

    @property
    def verdict(self) -> str:
        """ "right" (score 1), "wrong" (0), "partial" or "unscored"."""
        if self.score is None:
            return "unscored"
        if self.score >= 1:
            return "right"
        return "wrong" if self.score <= 0 else "partial"


def find_generation_file(path: Path) -> Path:
    """The generation file at path, or the only one in the run folder path."""
    path = Path(path)
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"Generation file not found: {path}")
    hits = sorted(path.rglob("vsibench.json"))
    hits += sorted(path.rglob("*_samples_vsibench*.jsonl"))
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise FileNotFoundError(
            f"No vsibench.json or *_samples_vsibench.jsonl under {path}"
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


class Generations:
    """Model answers from an lmms-eval vsibench run, by question id.

    Reads both log formats: <task>.json with a "logs" list (the lmms-eval in
    thinking-in-space) and <date>_samples_vsibench.jsonl next to
    <date>_results.json (newer lmms-eval). Each record's "vsibench_score" (or
    "doc") holds the question id, the model output and its score.
    """

    def __init__(self, path: Path) -> None:
        self.path = find_generation_file(path)
        text = self.path.read_text(encoding="utf-8")
        if self.path.suffix == ".jsonl":
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
            self.model = self._model_from_results_json()
        else:
            d = json.loads(text)
            if not isinstance(d, dict) or not isinstance(d.get("logs"), list):
                raise ValueError(f'{self.path} has no "logs" list of samples')
            records = d["logs"]
            args = d.get("args") or {}
            self.model = (
                args.get("log_samples_suffix")
                or _pretrained(str(args.get("model_args") or ""))
                or str(args.get("model") or "")
            )
        self.model = self.model or self.path.parent.name
        self.records: dict[int, dict[str, Any]] = {}
        for r in records:
            s = r.get("vsibench_score") or r.get("doc") or {}
            if isinstance(s, dict) and s.get("id") is not None:
                self.records[int(s["id"])] = r
        self.unmatched: list[int] = []  # ids of no dataset question, after attach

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

    @staticmethod
    def prediction(q: Question, r: dict[str, Any]) -> Prediction:
        s = r.get("vsibench_score") or r.get("doc") or {}
        resps = r.get("filtered_resps") or r.get("resps") or [s.get("prediction")]
        while isinstance(resps, list):  # resps is a list of lists
            resps = resps[0] if resps else ""
        raw = str(resps if resps is not None else "")
        parsed = parse_answer(raw)
        score = next((s[m] for m in METRICS if s.get(m) is not None), None)
        args = r.get("arguments")
        prompt = r.get("input") or (args[0] if isinstance(args, list) and args else "")
        gt = s.get("ground_truth", r.get("target"))
        return Prediction(
            raw=raw,
            parsed=parsed,
            score=float(score) if score is not None else score_answer(q, parsed),
            ground_truth=None if gt is None else str(gt).strip(),
            prompt=str(prompt),
        )


def type_scores(qs: list[Question]) -> dict[str, float]:
    """Mean score per question type, over the questions with a scored answer."""
    by_type: dict[str, list[float]] = {}
    for q in qs:
        if q.pred is not None and q.pred.score is not None:
            by_type.setdefault(q.qtype, []).append(q.pred.score)
    return {t: sum(v) / len(v) for t, v in by_type.items()}


def overall_score(qs: list[Question]) -> float | None:
    """lmms-eval's vsibench "overall": the mean over question types of their
    mean score, with the three relative direction types averaged into one."""
    per = type_scores(qs)
    dirs = [
        per.pop(t) for t in MCA_TYPES if t.startswith("object_rel_dir") and t in per
    ]
    if dirs:
        per["object_rel_direction"] = sum(dirs) / len(dirs)
    return sum(per.values()) / len(per) if per else None


def mean_score(qs: list[Question]) -> float | None:
    """Plain mean score over the questions with a scored answer."""
    scores = [q.pred.score for q in qs if q.pred and q.pred.score is not None]
    return sum(scores) / len(scores) if scores else None


@dataclass(frozen=True)
class Filter:
    source: str | None = None
    qtype: str | None = None
    subset: str = "full"
    result: str | None = None  # a Prediction.verdict, or "missing"

    def keep(self, q: Question) -> bool:
        if self.source and q.source != self.source:
            return False
        if self.qtype and q.qtype != self.qtype:
            return False
        if self.subset == "debiased" and q.pruned is not False:
            return False
        if self.subset == "pruned" and q.pruned is not True:
            return False
        if self.result:
            return (q.pred.verdict if q.pred else "missing") == self.result
        return True

    def describe(self) -> str:
        parts = [p for p in (self.source, self.qtype) if p]
        if self.subset != "full":
            parts.append(self.subset)
        if self.result:
            parts.append(f"model {self.result}")
        return ", ".join(parts)


@dataclass
class SceneMeta:
    room_size: float | None  # m²
    object_counts: dict[str, int] = field(default_factory=dict)


def load_meta(meta_dir: Path | None) -> dict[str, SceneMeta]:
    """Scene name -> meta info, from thinking-in-space's data/meta_info."""
    out: dict[str, SceneMeta] = {}
    if meta_dir is None or not meta_dir.is_dir():
        return out
    for p in sorted(meta_dir.glob("*.json")):
        for scene, m in json.loads(p.read_text(encoding="utf-8")).items():
            if not isinstance(m, dict):
                continue
            size = m.get("room_size")
            counts = m.get("object_counts") or {}
            out[str(scene)] = SceneMeta(
                float(size) if isinstance(size, (int, float)) else None,
                {str(k): int(v) for k, v in counts.items()},
            )
    return out


class Dataset:
    def __init__(self, root: Path, meta_dir: Path | None = None) -> None:
        self.root = Path(root)
        path = self.root / "test.jsonl"
        if not path.is_file():
            raise FileNotFoundError(
                f"VSI-Bench questions not found: {path}  (use --root, see --help)"
            )
        pruned_path = self.root / "pruned_ids.txt"
        pruned_ids = None
        if pruned_path.is_file():
            words = pruned_path.read_text(encoding="utf-8").split()
            pruned_ids = {int(w) for w in words if w.isdigit()}
        self.questions = sorted(
            (
                Question.from_json(json.loads(line), pruned_ids)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ),
            key=question_order,
        )
        self.has_pruned = any(q.pruned is not None for q in self.questions)
        self.by_scene: dict[str, list[Question]] = {}
        self.source_of: dict[str, str] = {}
        for q in self.questions:
            self.by_scene.setdefault(q.scene, []).append(q)
            self.source_of.setdefault(q.scene, q.source)
        self.meta = load_meta(meta_dir)
        self.gen: Generations | None = None

    def attach(self, gen: Generations) -> None:
        """Give each question its answer in gen (joined on the question id)."""
        self.gen = gen
        ids = set()
        for q in self.questions:
            ids.add(q.id)
            r = gen.records.get(q.id)
            q.pred = None if r is None else gen.prediction(q, r)
        gen.unmatched = sorted(i for i in gen.records if i not in ids)

    def scenes(self) -> list[str]:
        """Scene names, by source dataset then name."""

        def key(s: str) -> tuple[int, str]:
            src = self.source_of[s]
            return (SOURCES.index(src) if src in SOURCES else len(SOURCES), s)

        return sorted(self.by_scene, key=key)

    def scene_questions(self, scene: str, flt: Filter | None = None) -> list[Question]:
        qs = self.by_scene.get(scene, [])
        return [q for q in qs if flt is None or flt.keep(q)]

    def type_counts(self) -> collections.Counter[str]:
        return collections.Counter(q.qtype for q in self.questions)

    def video_path(self, scene: str) -> Path:
        return self.root / self.source_of.get(scene, "") / f"{scene}.mp4"

    def resolve(self, name: str) -> str:
        """A scene name from a name, a unique prefix or a video file name."""
        for cand in (name, Path(name).stem):
            if cand in self.by_scene:
                return cand
        name = Path(name).stem
        hits = sorted(s for s in self.by_scene if s.startswith(name))
        if len(hits) == 1:
            return hits[0]
        if not hits:
            raise ValueError(f"No scene matching '{name}'")
        more = " ..." if len(hits) > 10 else ""
        raise ValueError(f"'{name}' is ambiguous: {', '.join(hits[:10])}{more}")


# --------------------------------------------------------------------------- #
# Text shown in the GUI (pure functions, so they can be tested)
# --------------------------------------------------------------------------- #
@dataclass
class SceneRow:
    scene: str
    source: str
    n_questions: int
    n_mca: int
    n_debiased: int | None
    room_size: float | None
    has_video: bool
    score: float | None = None  # the model's mean score, with a generation file

    @property
    def n_na(self) -> int:
        return self.n_questions - self.n_mca


def scene_rows(ds: Dataset, flt: Filter) -> list[SceneRow]:
    """One row per scene with at least one question passing the filter."""
    rows = []
    for scene in ds.scenes():
        qs = ds.scene_questions(scene, flt)
        if not qs:
            continue
        meta = ds.meta.get(scene)
        rows.append(
            SceneRow(
                scene=scene,
                source=ds.source_of[scene],
                n_questions=len(qs),
                n_mca=sum(q.is_mca for q in qs),
                n_debiased=(
                    sum(q.pruned is False for q in qs) if ds.has_pruned else None
                ),
                room_size=meta.room_size if meta else None,
                has_video=ds.video_path(scene).exists(),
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


def position_text(pb: Playback) -> str:
    """Where playback is: time and frame, plus which sampled frame in frame mode."""
    when = f"{fmt_ts(pb.t)} / {fmt_ts(pb.duration)}"
    if pb.frame_mode:
        n = len(pb.sample)
        return f"sampled frame {pb.si + 1}/{n}   (video frame {pb.frame}, {when})"
    return f"{when}   frame {pb.frame}"


def meta_text(q: Question) -> str:
    kind = "multiple choice" if q.is_mca else "numerical"
    text = f"id {q.id}  |  {q.qtype} ({kind})"
    if q.subset == "debiased":
        text += "  |  in VSI-Bench-Debiased"
    elif q.subset == "pruned":
        text += "  |  pruned from VSI-Bench-Debiased"
    return text


VERDICT_TAGS = {
    "right": "model_ok",
    "wrong": "model_bad",
    "partial": "model_partial",
    "unscored": "model_none",
}


def model_cell(q: Question) -> tuple[str, str]:
    """(model column text, row tag) for the question list."""
    p = q.pred
    if p is None:
        return "-", "none"
    answer = p.parsed or "?"
    tag = {"right": "ok", "wrong": "bad", "partial": "partial"}.get(p.verdict, "none")
    if q.is_mca or p.score is None:
        mark = {"ok": " ✓", "bad": " ✗"}.get(tag, "")
        return f"{answer}{mark}", tag
    return f"{answer} ({pct(p.score, 0)}%)", tag


def _model_lines(q: Question, p: Prediction, max_raw: int) -> list[tuple[str, str]]:
    answer = p.parsed or "?"
    if q.is_mca:
        verdict = {"right": "correct", "wrong": f"wrong (correct: {q.ground_truth})"}
        text = f"Model answered {answer}: {verdict.get(p.verdict, 'unscored')}"
    else:
        unit = UNITS.get(q.qtype, "")
        text = f"Model answered {answer}{' ' + unit if unit and p.parsed else ''}: "
        if p.score is None:
            text += "unscored"
        else:
            text += f"MRA {p.score:.2f}"
            pred, gt = _to_float(p.parsed), _to_float(q.ground_truth)
            if pred is not None and gt:
                text += f", {abs(pred - gt) / gt:.0%} off"
        text += f" (answer {q.answer_text()})"
    out = [("\n", ""), (text + "\n", VERDICT_TAGS[p.verdict])]
    raw = " ".join(p.raw.split())
    if raw != p.parsed:
        if len(raw) > max_raw:
            raw = raw[: max_raw - 3] + "..."
        out.append((f"raw output: {raw or '(empty)'}\n", "raw"))
    if p.ground_truth is not None and p.ground_truth != q.ground_truth:
        note = (
            f"note: the ground truth is {p.ground_truth} in the generation file "
            f"but {q.ground_truth} in the dataset\n"
        )
        out.append((note, "warn"))
    return out


def question_lines(
    q: Question, with_model: bool = False, max_raw: int = 300
) -> list[tuple[str, str]]:
    """The question panel as (text, tag) segments; tags pick colours in the GUI.

    Options are tagged "correct" (the ground truth), "wrong" (a wrong model
    pick) or "option"; a numerical answer is one "answer" segment. The model's
    answer follows if the question has one, or if with_model (a generation
    file is loaded) a note that it has none.
    """
    out = [(q.question.strip() + "\n", "question")]
    p = q.pred
    if q.is_mca:
        gt = q.ground_truth.upper()
        picked = p.parsed.upper() if p is not None else None
        items = q.option_items()
        for letter, text in items:
            label = f"{letter}. {text}" if letter else text
            marks = []
            if letter and letter == gt:
                marks.append("correct")
            if letter and letter == picked:
                marks.append("model")
            if "correct" in marks:
                sym, tag = "✓", "correct"
            elif marks:
                sym, tag = "✗", "wrong"
            else:
                sym, tag = "", "option"
            suffix = f"   ← {' + '.join(marks)}" if marks else ""
            out.append((f"{sym}\t{label}{suffix}\n", tag))
        if gt not in {letter for letter, _ in items}:
            note = f"note: the ground truth {q.ground_truth!r} is not an option\n"
            out.append((note, "warn"))
    else:
        out.append((f"Answer: {q.answer_text()}\n", "answer"))
    if p is not None:
        out += _model_lines(q, p, max_raw)
    elif with_model:
        out += [("\n", ""), ("Model: no answer for this question\n", "model_none")]
    return out


def scene_lines(meta: SceneMeta | None) -> list[tuple[str, str]]:
    """The scene's meta info for the question panel."""
    if meta is None:
        return []
    out = [("Scene\n", "section")]
    if meta.room_size is not None:
        out.append((f"room size {meta.room_size:.1f} m²\n", "scene"))
    if meta.object_counts:
        counts = sorted(meta.object_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        objs = ", ".join(f"{k} ×{v}" for k, v in counts)
        out.append((f"objects: {objs}\n", "scene"))
    return out


# --------------------------------------------------------------------------- #
# Playback logic (no GUI, no decoding)
# --------------------------------------------------------------------------- #
def sample_frames(n_frames: int, k: int = N_SAMPLED) -> list[int]:
    """The k frames the VSI-Bench evaluation gives a model, for a video of n_frames.

    Same as `np.linspace(0, n_frames - 1, k, dtype=int)` in lmms-eval's
    llava_onevision, llava_vid and longva video loaders (thinking-in-space runs
    them with k=32): evenly spaced from the first frame to the last, with
    repeats when the video has fewer than k frames.
    """
    last = max(0, n_frames - 1)
    if k <= 1:
        return [0] * max(k, 0)
    step = last / (k - 1)  # numpy's arithmetic, so the floor lands identically
    return [math.floor(i * step) for i in range(k - 1)] + [last]


class Playback:
    """Playback position (a frame index), pause state and speed.

    In frame mode only the frames in `sample` (what a model gets) are shown:
    seeks snap to the nearest of them, steps and playback go from one to the
    next, and playing shows SLIDE_FPS of them per second (times the speed).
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
# Video decoding (as in ucs-bench/inspect_generations.py)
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
    """Tk front end: a scene list, and a player with the question panel."""

    SKIP_S = 5.0
    BIG_SKIP_S = 30.0
    PANEL_W = 500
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
        self.frame_mode = frame_mode  # kept from scene to scene
        self.n_sampled = n_sampled
        self.rows: list[SceneRow] = []
        self.scene: str | None = None  # the open scene, while the player shows
        self.questions: list[Question] = []  # its questions passing the filter
        self.q_index: int | None = None  # the question in the panel
        self.pb: Playback | None = None  # None: no video for the open scene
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
    def _set_title(self, scene: str | None = None) -> None:
        parts = ["VSI-Bench"]
        if self.ds.gen is not None:
            parts.append(self.ds.gen.model)
        if scene is not None:
            parts.append(scene)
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
            "<Prior>": lambda: self.next_scene(-1),
            "<Next>": lambda: self.next_scene(1),
            "<KeyPress-f>": self.toggle_frame_mode,
            "<Escape>": self.close_scene,
        }
        for seq, fn in self.keys.items():
            self.root.bind(seq, self._key_handler(fn))

    def _key_handler(self, fn: Callable[[], None]) -> Callable[[tk.Event], str | None]:
        return lambda _e: self._on_key(fn)

    def _on_key(self, fn: Callable[[], None]) -> str | None:
        if self.scene is None:  # scene list: let the list handle its keys
            return None
        fn()
        return "break"

    def _build_picker(self) -> ttk.Frame:
        ds = self.ds
        f = ttk.Frame(self.root, padding=12)
        ttk.Label(f, text="VSI-Bench", style="Title.TLabel").pack(anchor="w")
        scenes = ds.scenes()
        n_vid = sum(ds.video_path(s).exists() for s in scenes)
        info = (
            f"{ds.root}   |   {len(scenes)} scenes, {len(ds.questions)} questions"
            f"   |   videos found for {n_vid} scenes"
        )
        if not ds.has_pruned:
            info += "   |   no pruned_ids.txt: no Debiased subset"
        if not ds.meta:
            info += "   |   no scene meta info"
        ttk.Label(f, text=info, style="Small.TLabel").pack(anchor="w", pady=(2, 0))
        gen = ds.gen
        if gen is not None:
            qs = ds.questions
            n = sum(q.pred is not None for q in qs)
            text = f"model {gen.model}   |   answers to {n}/{len(qs)} questions"
            if gen.unmatched:
                text += f" ({len(gen.unmatched)} more match no question)"
            text += f"   |   lmms-eval overall {pct(overall_score(qs))}"
            if ds.has_pruned:
                debiased = [q for q in qs if q.pruned is False]
                text += f", Debiased {pct(overall_score(debiased))}"
            ttk.Label(f, text=text, font=self.f_bold).pack(anchor="w", pady=(6, 0))
            ttk.Label(f, text=str(gen.path), style="Small.TLabel").pack(anchor="w")
        ttk.Frame(f, height=8).pack()

        bar = ttk.Frame(f)
        bar.pack(fill="x", pady=(0, 6))
        counts = ds.type_counts()
        scores = type_scores(ds.questions)
        types = list(QUESTION_TYPES)
        types += sorted(t for t in counts if t not in QUESTION_TYPES)

        def type_label(t: str) -> str:
            label = f"{t} ({counts[t]})"
            return f"{label}  {pct(scores[t])}" if t in scores else label

        self._choices: dict[str, dict[str, str | None]] = {
            "source": {ALL: None, **{s: s for s in SOURCES}},
            "type": {ALL: None, **{type_label(t): t for t in types}},
            "subset": {s: s for s in SUBSETS},
        }
        boxes = [("source", 14), ("type", 42), ("subset", 10)]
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
            if name == "subset" and not ds.has_pruned:
                box.configure(state="disabled")
            box.pack(side="left", padx=(0, 14))
            box.bind("<<ComboboxSelected>>", lambda _e: self._on_filter())
            self._vars[name] = var
        self.count_lbl = ttk.Label(bar, style="Small.TLabel")
        self.count_lbl.pack(side="right")

        ttk.Label(
            f, text="Double-click a scene, or select it and press Enter, to open it."
        ).pack(anchor="w", pady=(0, 6))
        # packed before the list, so a short window shrinks the list, not this
        ttk.Button(f, text="Open selected scene", command=self._open_selected).pack(
            side="bottom", anchor="e", pady=(8, 0)
        )
        body = ttk.Frame(f)
        body.pack(fill="both", expand=True)
        cols: tuple[str, ...] = ("source", "questions", "choice", "numerical", "debiased", "room m²", "video")  # fmt: skip
        if gen is not None:
            cols += ("model %",)
        tree = ttk.Treeview(
            body, columns=cols, show="tree headings", selectmode="browse"
        )
        tree.heading("#0", text="scene")
        tree.column("#0", width=220, stretch=True)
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
        assert self.scene is not None
        scene, pb = self.scene, self.pb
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
            top, text="◀ Scenes (Esc)", command=self.close_scene, takefocus=False
        ).pack(side="left")
        ttk.Label(top, text=f"  {scene}", style="Header.TLabel").pack(side="left")
        n_all = len(self.ds.scene_questions(scene))
        info = f"   {self.ds.source_of.get(scene, '?')}   |   {len(self.questions)}"
        if len(self.questions) < n_all:
            info += f" of {n_all} questions ({self.flt.describe()})"
        else:
            info += " questions"
        if self.ds.gen is not None:
            info += f"   |   model {pct(mean_score(self.questions), 0)}%"
        ttk.Label(top, text=info, style="Small.TLabel").pack(side="left")
        ttk.Button(
            top,
            text="Next scene ▶",
            command=lambda: self.next_scene(1),
            takefocus=False,
        ).pack(side="right")
        ttk.Button(
            top,
            text="◀ Previous scene",
            command=lambda: self.next_scene(-1),
            takefocus=False,
        ).pack(side="right", padx=4)

        self.video = tk.Canvas(
            left, width=960, height=560, bg="black", highlightthickness=0
        )
        self.video.grid(row=1, column=0, sticky="nsew")
        self._img = self.video.create_image(480, 280, anchor="center")
        self._msg = self.video.create_text(
            480, 280, text=self.video_msg, fill="#d0d7de", font=self.f_body, width=700
        )
        self.video.bind("<Configure>", lambda _e: self._redisplay())

        self.timeline = tk.Canvas(
            left, height=32, bg="#f6f8fa", highlightthickness=0, cursor="hand2"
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
        ttk.Label(ctl, text="  speed").pack(side="left")
        btn("−", self.slower, width=3)
        self.speed_lbl = ttk.Label(ctl, width=5, anchor="center", font=self.f_bold)
        self.speed_lbl.pack(side="left")
        btn("+", self.faster, width=3)
        self.frame_var = tk.BooleanVar(master=self.root, value=self.frame_mode)
        self.frame_check = ttk.Checkbutton(
            ctl,
            text=f"only the {self.n_sampled} model frames (f)",
            variable=self.frame_var,
            command=lambda: self.set_frame_mode(self.frame_var.get()),
            takefocus=False,
        )
        self.frame_check.pack(side="left", padx=(14, 0))
        buttons.append(self.frame_check)
        self.time_lbl = ttk.Label(left, font=self.f_body)
        self.time_lbl.grid(row=4, column=0, sticky="w", pady=(4, 0))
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
        self.text.tag_configure("answer", foreground=GREEN, font=self.f_bold)
        self.text.tag_configure(
            "wrong", foreground="#82071e", background="#ffebe9", **opt
        )
        self.text.tag_configure("model_ok", foreground=GREEN, font=self.f_bold)
        self.text.tag_configure("model_bad", foreground=RED, font=self.f_bold)
        self.text.tag_configure("model_partial", foreground=AMBER, font=self.f_bold)
        self.text.tag_configure("model_none", foreground=GREY, font=self.f_bold)
        self.text.tag_configure("raw", foreground="#57606a")
        self.text.tag_configure("warn", foreground="#9a6700")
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
        widths = {"type": 104, "answer": 64}
        if with_model:
            widths["model"] = 72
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
                q.answer_text(),
                *((model,) if with_model else ()),
                " ".join(q.question.split()),
            )
            tags = (tag,) if with_model else ()
            qt.insert("", "end", iid=str(i), text=str(i + 1), values=values, tags=tags)
        qt.tag_configure("ok", foreground=GREEN)
        qt.tag_configure("bad", foreground=RED)
        qt.tag_configure("partial", foreground=AMBER)
        qt.tag_configure("none", foreground=GREY)
        sb = ttk.Scrollbar(qf, orient="vertical", command=qt.yview)
        qt.configure(yscrollcommand=sb.set)
        qt.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        qt.bind("<<TreeviewSelect>>", self._on_question_row)
        self.qtree = qt
        return f

    # ---- scene list ------------------------------------------------------- #
    def set_filter(self, flt: Filter) -> None:
        """Show the scenes with questions passing flt (and select it in the bar)."""
        self.flt = flt
        for name, value in (
            ("source", flt.source),
            ("type", flt.qtype),
            ("subset", flt.subset),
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
            chosen("source"),
            chosen("type"),
            chosen("subset") or "full",
            chosen("model"),
        )
        self.refresh_rows()
        self.picker_tree.focus_set()

    def refresh_rows(self) -> None:
        self.rows = scene_rows(self.ds, self.flt)
        tree = self.picker_tree
        selected = list(tree.selection())
        tree.delete(*tree.get_children())
        for r in self.rows:
            tree.insert(
                "",
                "end",
                iid=r.scene,
                text=r.scene,
                values=(
                    r.source,
                    r.n_questions,
                    r.n_mca,
                    r.n_na,
                    "-" if r.n_debiased is None else r.n_debiased,
                    "-" if r.room_size is None else f"{r.room_size:.1f}",
                    "ok" if r.has_video else "missing",
                )
                + ((pct(r.score, 0),) if self.ds.gen is not None else ()),
                tags=() if r.has_video else ("missing",),
            )
        keep = [s for s in selected if tree.exists(s)]
        if keep or self.rows:
            self._select_row(keep[0] if keep else self.rows[0].scene)
        n = sum(r.n_questions for r in self.rows)
        text = f"{len(self.rows)} scenes, {n} questions"
        if self.ds.gen is not None:
            shown = [q for q in self.ds.questions if self.flt.keep(q)]
            text += f", overall {pct(overall_score(shown))}"
        self.count_lbl.configure(text=text)

    def _select_row(self, scene: str) -> None:
        tree = self.picker_tree
        if tree.exists(scene):
            tree.selection_set(scene)
            tree.focus(scene)
            tree.see(scene)

    def _open_selected(self) -> None:
        sel = self.picker_tree.selection()
        if sel:
            self.open_scene(sel[0])

    # ---- screens ---------------------------------------------------------- #
    def open_scene(self, scene: str) -> None:
        """Show the player for scene (just its questions if it has no video)."""
        path = self.ds.video_path(scene)
        reader, msg = None, ""
        if not path.exists():
            msg = f"No video for this scene:\n{path}"
        else:
            try:
                reader = VideoReader(path)
            except RuntimeError as e:
                msg = str(e)
        self.close_scene()
        self.scene, self.reader, self.video_msg = scene, reader, msg
        self.pb = None
        if reader is not None:
            self.pb = Playback(reader.fps, reader.n_frames, self.n_sampled)
            self.pb.set_frame_mode(self.frame_mode)
        self.questions = self.ds.scene_questions(scene, self.flt)
        self.q_index = 0 if self.questions else None
        self.picker.pack_forget()
        self.player = self._build_player()
        self.player.pack(fill="both", expand=True)
        self._set_title(scene)
        self.root.focus_set()  # keys go to the player, not the hidden scene list
        self.root.update_idletasks()
        self._update_panel()
        self._render()
        if self.pb is not None:
            self._after = self.root.after(self.POLL_MS, self._tick)

    def close_scene(self) -> None:
        if self._after is not None:
            self.root.after_cancel(self._after)
            self._after = None
        if self.reader is not None:
            self.reader.close()
            self.reader = None
        scene = self.scene
        self.scene, self.pb, self._photo = None, None, None
        self.questions, self.q_index = [], None
        if self.player is not None:
            self.player.destroy()
            self.player = None
        if not self.picker.winfo_ismapped():
            self.picker.pack(fill="both", expand=True)
        self._set_title()
        if scene is not None:
            self._select_row(scene)
        self.picker_tree.focus_set()

    def next_scene(self, delta: int) -> None:
        """Open the scene delta rows away in the scene list."""
        ids = [r.scene for r in self.rows]
        if self.scene is None or not ids:
            return
        if self.scene in ids:
            i = ids.index(self.scene) + delta
        else:
            i = 0 if delta > 0 else len(ids) - 1
        if 0 <= i < len(ids):
            self.open_scene(ids[i])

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

    def set_frame_mode(self, on: bool) -> None:
        """Show only the sampled frames a model gets (on), or the whole video."""
        self.frame_mode = on
        if self.scene is not None and self.frame_var.get() != on:
            self.frame_var.set(on)
        self._last, self._acc = time.perf_counter(), 0.0  # the frame rate changes
        self._act(lambda pb: pb.set_frame_mode(on))

    def toggle_frame_mode(self) -> None:
        self.set_frame_mode(not self.frame_mode)

    def slower(self) -> None:
        self._act(Playback.slower)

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
        """Draw the video frame, timeline and playback labels."""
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
        """Show the current question (and the scene's meta info) in the panel."""
        i = self.q_index
        if i is None:
            text = "No questions for this scene"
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
        if self.scene is not None:
            lines += scene_lines(self.ds.meta.get(self.scene))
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
        if self.scene is None:
            return
        c = self.timeline
        c.delete("all")
        w, h = self._canvas_size(c)
        x0, x1, y0, y1 = 8, w - 8, 10, h - 10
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
        if pb.frame_mode:  # a tick per sampled frame
            for f in set(pb.sample):
                c.create_line(X(f), y0 - 3, X(f), y1 + 3, fill="#0969da", width=1)
        c.create_line(x, y0 - 6, x, y1 + 6, fill="#24292f", width=2)


# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "gen",
        nargs="?",
        type=Path,
        help=(
            "model answers to show: an lmms-eval vsibench.json or "
            "*_samples_vsibench.jsonl, or a run folder holding one"
        ),
    )
    ap.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help=f"dataset root (default: {DEFAULT_ROOT})",
    )
    ap.add_argument(
        "--meta",
        type=Path,
        default=DEFAULT_META,
        help=f"scene meta info folder, skipped if missing (default: {DEFAULT_META})",
    )
    ap.add_argument("--scene", help="open this scene directly (name or unique prefix)")
    ap.add_argument("--source", choices=SOURCES, help="only scenes of this dataset")
    ap.add_argument(
        "--type", dest="qtype", choices=QUESTION_TYPES, help="only this question type"
    )
    ap.add_argument(
        "--subset",
        choices=SUBSETS,
        default="full",
        help=(
            "full set (default), VSI-Bench-Debiased, or the questions it left out "
            "(pruned)"
        ),
    )
    ap.add_argument(
        "--result",
        choices=RESULTS,
        help="with generations: only questions the model got right / partly right "
        "(numbers) / wrong, or has no answer for",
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
        help=f"frames per video a model gets, for frame mode (default: {N_SAMPLED})",
    )
    return ap.parse_args(argv)


def positive_int(s: str) -> int:
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {n}")
    return n


def load(args: argparse.Namespace) -> tuple[Dataset, Filter, str | None]:
    """The dataset, the initial filter and the scene to open (if any)."""
    ds = Dataset(args.root, args.meta)
    if args.gen is not None:
        ds.attach(Generations(args.gen))
    elif args.result:
        raise ValueError("--result needs a generation file")
    flt = Filter(args.source, args.qtype, args.subset, args.result)
    if flt.subset != "full" and not ds.has_pruned:
        raise FileNotFoundError(
            f"--subset {flt.subset} needs {ds.root / 'pruned_ids.txt'}"
        )
    scene = ds.resolve(args.scene) if args.scene else None
    return ds, flt, scene


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        ds, flt, scene = load(args)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))
    if sys.platform == "win32":  # sharp text on high-DPI screens
        try:
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)  # type: ignore[attr-defined]
        except (AttributeError, OSError):
            pass
    root = tk.Tk()
    app = App(root, ds, flt, frame_mode=args.frame_mode, n_sampled=args.frames)
    if scene is not None:
        app.open_scene(scene)
    root.mainloop()


if __name__ == "__main__":
    main()
