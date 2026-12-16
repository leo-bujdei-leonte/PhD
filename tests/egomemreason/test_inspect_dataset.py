"""Tests for egomemreason/inspect_dataset.py.  Run with `pytest` from the repo root."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "egomemreason"))

import inspect_dataset as ie
from inspect_dataset import (
    DAY,
    Dataset,
    Filter,
    Frame,
    FrameSource,
    Generations,
    Playback,
    Question,
)

LEVEL = 20  # the k-th frame of a synthetic clip folder is filled with grey k * LEVEL


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def row(i, identity, query_time, qtype, question, options, **extra) -> dict:
    return {
        "example_id": i,
        "p_id": f"{identity}_{query_time.replace(', ', '_').replace(':', '_')}_q{i:03d}",
        "identity": identity,
        "query_time": query_time,
        "question": question,
        "options": options,
        "query_type": qtype,
        **extra,
    }


OPTS4 = {"A": "Pancake", "B": "Rice", "C": "Burger", "D": "Dumplings"}
ROWS = [  # synthetic questions in the public schema (no answers)
    row(1, "A1_JAKE", "DAY2, 12:00:00", "Activity Pattern", "What do I most often eat?", OPTS4),
    row(2, "A1_JAKE", "DAY2, 12:00:00", "Event Ordering", "In which order did I do these?", {"A": "x, y", "B": "y, x"}),
    row(3, "A1_JAKE", "DAY1, 10:00:03", "Temporal Counting", "How many times did I sit down?", {"A": "1", "B": "2", "C": "3"}),
    row(4, "A2_ALICE", "DAY1, 10:00:02", "Cumulative State Tracking", "Where is the cup now?", {"A": "table", "B": "sink"}),
    row(5, "A1_JAKE", "DAY2, 12:00:00", "Event Ordering", "Which came first?", {"A": "x", "B": "y"}),
]  # fmt: skip
GROUPS = ["A1_JAKE DAY1 10:00:03", "A1_JAKE DAY2 12:00:00", "A2_ALICE DAY1 10:00:02"]


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def write_jpg(path: Path, level: int) -> None:
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", np.full((32, 32, 3), level, np.uint8))
    assert ok
    buf.tofile(str(path))


def make_pool(root: Path) -> Path:
    """A 1-fps pool as egolife_frames.py writes it, for A1_JAKE:
    DAY1 10:00:00-10:00:04 (5 frames, with frames.json), and DAY2
    09:00:00-09:00:02 (3 frames, no frames.json). Returns the EgoLife root."""
    clip1 = root / "frames" / "A1_JAKE" / "DAY1" / "DAY1_A1_JAKE_10000000"
    for k in range(5):
        write_jpg(clip1 / f"{k:02d}.jpg", k * LEVEL)
    (clip1 / "frames.json").write_text(json.dumps([[k, k + 0.02] for k in range(5)]))
    clip2 = root / "frames" / "A1_JAKE" / "DAY2" / "DAY2_A1_JAKE_09000000"
    for k in range(3):
        write_jpg(clip2 / f"{k:02d}.jpg", 200 + k)
    return root


@pytest.fixture
def ann(tmp_path) -> Path:
    return write_jsonl(tmp_path / "data" / "annotations_public.jsonl", ROWS)


@pytest.fixture
def pool(tmp_path) -> Path:
    return make_pool(tmp_path / "EgoLife")


@pytest.fixture
def ds(ann, pool) -> Dataset:
    return Dataset(ann, FrameSource(pool))


# --------------------------------------------------------------------------- #
# Times
# --------------------------------------------------------------------------- #
def test_times():
    assert ie.parse_query_time("DAY6, 13:11:38") == 6 * DAY + 13 * 3600 + 11 * 60 + 38
    assert ie.parse_query_time(" day2,9:05:00 ") == 2 * DAY + 9 * 3600 + 300
    with pytest.raises(ValueError):
        ie.parse_query_time("DAY6 13h")
    assert ie.hhmmsscc("11094208") == pytest.approx(11 * 3600 + 9 * 60 + 42.08)
    assert ie.hhmmsscc(590000) == 59 * 60  # an int loses the leading zeros
    assert ie.index_time("DAY3", "14220500") == 3 * DAY + 14 * 3600 + 22 * 60 + 5
    assert ie.fmt_time(3 * DAY + 14 * 3600 + 22 * 60 + 5.9) == "DAY3 14:22:05"
    assert ie.fmt_span(45) == "45 s"
    assert ie.fmt_span(13 * 60 + 5) == "13 min 5 s"
    assert ie.fmt_span(25 * 3600 + 13 * 60) == "25 h 13 min"
    assert ie.fmt_span(2 * DAY + 3 * 3600) == "2 d 3 h"
    assert ie.clip_start("DAY1_A1_JAKE_11094208") == pytest.approx(DAY + 40182.08)
    assert ie.clip_start("notes") is None


# --------------------------------------------------------------------------- #
# Questions
# --------------------------------------------------------------------------- #
def test_question_options_and_answer():
    q = Question.from_json(ROWS[0])
    assert q.options == OPTS4 and q.answer is None
    assert q.memory == "behaviour" and q.group == "A1_JAKE DAY2 12:00:00"
    # a datasets struct has every letter; list forms; a private answer
    struct = dict(ROWS[1], options={"A": "x", "B": "y", "C": None}, correct_answer="b")
    assert Question.from_json(struct).options == {"A": "x", "B": "y"}
    assert Question.from_json(struct).answer == "B"
    lines = dict(ROWS[1], options=["A. x, y", "B) y, x"])
    assert Question.from_json(lines).options == {"A": "x, y", "B": "y, x"}
    objs = dict(ROWS[1], options=[{"id": "A", "text": "x"}, {"id": "B", "text": "y"}])
    assert Question.from_json(objs).options == {"A": "x", "B": "y"}
    with pytest.raises(ValueError, match="question 2"):
        Question.from_json(dict(ROWS[1], query_time="noon"))


def test_dataset(ann, tmp_path):
    ds = Dataset(ann.parent)  # the folder works too
    assert len(ds.questions) == 5 and not ds.has_key
    assert list(ds.groups) == GROUPS  # by participant, then query time
    # within a group, by query type (the paper's order), then id
    assert [q.id for q in ds.groups["A1_JAKE DAY2 12:00:00"]] == [2, 5, 1]
    assert ds.identities() == ["A1_JAKE", "A2_ALICE"]
    assert ds.resolve_question("3").id == 3
    assert ds.resolve_question(ROWS[3]["p_id"]).id == 4
    with pytest.raises(ValueError):
        ds.resolve_question("99")
    assert not ds.frames.found
    # a json list of records (EGOMEM_DATA may be the benchmark json)
    listed = tmp_path / "bench.json"
    listed.write_text(json.dumps(ROWS))
    assert len(Dataset(listed).questions) == 5
    with pytest.raises(FileNotFoundError):
        Dataset(tmp_path / "nowhere")
    bad = write_jsonl(tmp_path / "bad" / "a.jsonl", [{"question": "?"}])
    with pytest.raises(ValueError, match="example_id"):
        Dataset(bad)


def test_filter_and_rows(ds):
    rows = ie.group_rows(ds, Filter())
    assert [r.key for r in rows] == GROUPS
    assert rows[1].types_text() == "Ordering ×2, Activity"
    rows = ie.group_rows(ds, Filter(identity="A1_JAKE", qtype="Event Ordering"))
    assert [(r.key, r.n_questions) for r in rows] == [("A1_JAKE DAY2 12:00:00", 2)]
    assert Filter("A1_JAKE", "Event Ordering").describe() == "A1_JAKE, Event Ordering"
    # without generations every question is "missing"
    assert len(ie.group_rows(ds, Filter(result="missing"))) == 3
    assert ie.group_rows(ds, Filter(result="unscored")) == []


# --------------------------------------------------------------------------- #
# Frames
# --------------------------------------------------------------------------- #
def test_pool_frames(pool):
    src = FrameSource(pool)
    assert src.kind == "tree" and src.where == pool / "frames"
    frames = src.frames("A1_JAKE")
    assert len(frames) == 8
    assert frames[0].t == pytest.approx(DAY + 36000.02)  # frames.json's time
    assert frames[5].t == 2 * DAY + 9 * 3600  # no frames.json: second k
    assert frames[0].path.endswith("00.jpg") and frames[0].offset is None
    assert src.before("A1_JAKE", ie.parse_query_time("DAY1, 10:00:03")) == 3
    assert src.before("A1_JAKE", ie.parse_query_time("DAY2, 12:00:00")) == 8
    assert src.frames("A2_ALICE") == []
    # the frames folder itself works too
    assert FrameSource(pool / "frames").frames("A1_JAKE") == frames


def test_tree_listing_is_cached(pool, monkeypatch):
    base = pool / "frames" / "A1_JAKE"
    cache = base / ie.CACHE_NAME
    first = ie.cached_tree_frames(base)
    assert first == ie.tree_frames(base) and len(first) == 8
    assert cache.is_file()

    def listed_again(_base):
        raise AssertionError("the frames were listed again")

    with monkeypatch.context() as m:  # unchanged folders: read from the cache
        m.setattr(ie, "tree_frames", listed_again)
        assert ie.cached_tree_frames(base) == first
        assert FrameSource(pool).frames("A1_JAKE") == first
    write_jpg(base / "DAY2" / "DAY2_A1_JAKE_09010000" / "00.jpg", 7)  # a new clip
    again = ie.cached_tree_frames(base)
    assert len(again) == 9 and again[-1].t == 2 * DAY + 9 * 3600 + 60
    cache.write_text("{not json")  # a broken cache is listed again and rewritten
    assert ie.cached_tree_frames(base) == again
    assert json.loads(cache.read_text())["version"] == ie.CACHE_VERSION
    assert ie.cached_tree_frames(pool / "frames" / "A6_SHURE") == []
    assert not (pool / "frames" / "A6_SHURE").exists()


def test_tree_listing_without_a_writable_cache(pool):
    base = pool / "frames" / "A1_JAKE"
    (base / ie.CACHE_NAME).mkdir()  # in the way: neither readable nor replaceable
    assert ie.cached_tree_frames(base) == ie.tree_frames(base)
    assert ie.cached_tree_frames(base) == ie.tree_frames(base)
    assert not (base / (ie.CACHE_NAME + ".tmp")).exists()


def test_index_frames_are_remapped(pool):
    """Index paths from the PVC are found under the index's folder."""
    pvc = "/pvc/data/EgoLife/frames/A1_JAKE/DAY1/DAY1_A1_JAKE_10000000"
    index = {
        "A1_JAKE": [
            {"day": "DAY1", "time": "10000102", "path": f"{pvc}/01.jpg"},
            {"day": "DAY1", "time": "10000002", "path": f"{pvc}/00.jpg"},
            {"day": "DAY1", "time": None, "path": f"{pvc}/bad.jpg"},  # skipped
        ]
    }
    (pool / "egolife_frames_index.json").write_text(json.dumps(index))
    src = FrameSource(pool)
    assert src.kind == "index"
    frames = src.frames("A1_JAKE")
    assert [f.t - DAY - 36000 for f in frames] == pytest.approx([0.02, 1.02])
    assert all(Path(f.path).is_file() for f in frames)
    assert Path(frames[0].path).name == "00.jpg"
    # the index file itself, and the per-participant split
    assert FrameSource(pool / "egolife_frames_index.json").frames("A1_JAKE") == frames
    per = pool / "egolife_frames_index_per_identity"
    per.mkdir()
    (per / "A1_JAKE.json").write_text(json.dumps(index["A1_JAKE"]))
    (pool / "egolife_frames_index.json").unlink()
    src = FrameSource(pool)
    assert src.kind == "per-identity" and src.frames("A1_JAKE") == frames
    assert FrameSource(per).frames("A1_JAKE") == frames


def test_missing_frames(tmp_path):
    src = FrameSource(tmp_path / "nothing")
    assert not src.found and "no EgoLife frames" in src.describe()
    assert src.frames("A1_JAKE") == []
    assert not FrameSource(tmp_path).found  # a folder without EgoLife in it


def test_clip_frames_and_reader(tmp_path, pool):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    clip = tmp_path / "clips" / "A2_ALICE" / "DAY1" / "DAY1_A2_ALICE_10000000.mp4"
    clip.parent.mkdir(parents=True)
    out = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 20, (64, 48))
    assert out.isOpened()
    for s in range(3):  # 3 s, each second a flat grey
        for _ in range(20):
            out.write(np.full((48, 64, 3), 40 + 80 * s, np.uint8))
    out.release()
    src = FrameSource(tmp_path / "clips")
    frames = src.frames("A2_ALICE")
    assert len(frames) == ie.CLIP_SECONDS  # a clip is taken to be 30 s
    assert frames[2] == Frame(DAY + 36002, str(clip), 2.0)
    reader = ie.FrameReader()
    means = [float(reader.read(f).mean()) for f in frames[:3]]
    assert means == pytest.approx([40, 120, 200], abs=12)
    assert reader.read(frames[29]) is None  # past the end of the clip
    jpg = FrameSource(pool).frames("A1_JAKE")[3]
    assert float(reader.read(jpg).mean()) == pytest.approx(3 * LEVEL, abs=3)
    assert reader.read(Frame(0, str(tmp_path / "gone.jpg"))) is None
    reader.close()


# --------------------------------------------------------------------------- #
# Generations
# --------------------------------------------------------------------------- #
def test_run_folder_predictions(ds, tmp_path):
    run = tmp_path / "runs" / "baseline-256"
    write_jsonl(
        run / "predictions.jsonl",
        [
            {"example_id": 1, "pred": "B", "submitted": "B", "raw_output": "Answer: B\nRice.", "num_frames": 256},
            {"example_id": 2, "pred": None, "submitted": "A", "raw_output": "I cannot tell."},
            {"example_id": 3, "pred": "C", "submitted": "C"},
            {"example_id": 999, "pred": "A"},
        ],
    )  # fmt: skip
    score = {"scores": {"Event Ordering": 38.0, "Overall": 32.4, "Spatial": 1.0}}
    (run / "score.json").write_text(json.dumps(score))
    gen = Generations(run)
    assert gen.model == "baseline-256" and gen.frame_count() == 256
    assert gen.space == {"Event Ordering": 38.0, "Overall": 32.4}
    ds.attach(gen)
    assert gen.unmatched == 1
    p1, p2 = ds.by_id[1].pred, ds.by_id[2].pred
    assert p1 and p1.letter == "B" and p1.verdict == "unscored" and p1.score is None
    assert p1.details == ["256 frames"]
    assert p2 and p2.letter is None and p2.submitted == "A" and p2.verdict == "unparsed"
    assert ds.by_id[4].pred is None
    assert ie.accuracy(ds.questions) is None
    assert [r.key for r in ie.group_rows(ds, Filter(result="unparsed"))] == [GROUPS[1]]
    assert ie.group_rows(ds, Filter())[1].model_text() == "1/3"
    assert ie.model_cell(ds.by_id[2]) == ("? → A", "none")
    assert ie.model_cell(ds.by_id[1]) == ("B", "")
    assert ie.model_cell(ds.by_id[4]) == ("-", "none")


def test_shards_keep_last_answer_without_error(ds, tmp_path):
    run = tmp_path / "run"
    write_jsonl(run / "shard_000/part_00/results.jsonl", [
        {"example_id": 1, "pred": "A", "raw_output": "A"},
        {"example_id": 2, "pred": None, "error": "RuntimeError('503')"},
    ])  # fmt: skip
    write_jsonl(run / "shard_000/part_01/results.jsonl", [
        {"example_id": 1, "pred": None, "error": "boom"},  # keeps part_00's
        {"example_id": 2, "pred": "B", "raw_output": "B"},  # replaces the error
    ])  # fmt: skip
    gen = Generations(run)
    assert len(gen.files) == 2 and gen.model == "run"
    ds.attach(gen)
    assert ds.by_id[1].pred.letter == "A"  # type: ignore[union-attr]
    assert ds.by_id[2].pred.letter == "B"  # type: ignore[union-attr]
    assert "2 shard files" in gen.describe()


def test_eval_script_output_with_answer_key(ds, tmp_path):
    """The benchmark's eval scripts write {"results": [...]} with the private key."""
    out = {
        "model": "gemini-3-flash",
        "results": [
            {"example_id": 1, "correct_answer": "A", "pred": "A", "raw_response": "A"},
            {"example_id": 2, "correct_answer": "A", "pred": "B", "raw_response": "B. y, x"},
            {"example_id": 3, "correct_answer": "B", "pred": "", "raw_response": "?"},
            # no example_id (the Qwen3VL script): joined on participant + question
            {"video_id": "A1_JAKE", "question": " Which  came first?", "pred": "B", "correct": True},
        ],
    }  # fmt: skip
    path = tmp_path / "eval_out.json"
    path.write_text(json.dumps(out))
    gen = Generations(path)
    assert gen.model == "gemini-3-flash"
    ds.attach(gen)
    verdicts = {q.id: q.pred.verdict if q.pred else None for q in ds.questions}
    assert verdicts == {1: "right", 2: "wrong", 3: "wrong", 4: None, 5: "right"}
    assert ie.accuracy(ds.questions) == pytest.approx(0.5)
    assert ie.group_rows(ds, Filter())[1].model_text() == "67"
    assert ie.model_cell(ds.by_id[2]) == ("B ✗", "bad")
    lines = ie.question_lines(ds.by_id[2], with_model=True)
    tags = {
        text.split("\t")[-1].split(".")[0]: tag for text, tag in lines if "\t" in text
    }
    assert tags == {"A": "correct", "B": "wrong"}
    assert ("Model answered B: wrong (correct: A)\n", "model_bad") in lines
    assert ("raw output: B. y, x\n", "raw") in lines


def test_submission_and_folder_choice(ds, tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "submission.json").write_text(
        json.dumps([{"example_id": 1, "predicted_answer": "D"}])
    )
    (sub / "summary.json").write_text("{}")
    gen = Generations(sub)
    ds.attach(gen)
    assert ds.by_id[1].pred and ds.by_id[1].pred.letter == "D"
    assert ds.by_id[1].pred.raw == ""
    # a bare model output (no pred field) is parsed like the reference script
    assert (
        Generations.prediction(ds.by_id[1], {"raw_output": "The answer is C."}).letter
        == "C"
    )
    assert (
        Generations.prediction(ds.by_id[1], {"raw_output": "dumplings!"}).letter == "D"
    )
    many = tmp_path / "many"
    many.mkdir()
    (many / "a.json").write_text("[]")
    (many / "b.jsonl").write_text("")
    with pytest.raises(ValueError, match="pick one"):
        Generations(many)
    with pytest.raises(FileNotFoundError):
        Generations(tmp_path / "missing")


def test_parse_choice():
    opts = {"A": "Pancake", "B": "Rice", "C": "Burger"}
    assert ie.parse_choice("B", opts) == "B"
    assert ie.parse_choice("Answer: (c)", opts) == "C"
    assert ie.parse_choice("I think B is right", opts) == "B"
    assert ie.parse_choice("D", opts) is None  # not an option
    assert ie.parse_choice("It is pancake.", opts) == "A"
    assert ie.parse_choice("", opts) is None


# --------------------------------------------------------------------------- #
# Text
# --------------------------------------------------------------------------- #
def test_question_lines_without_key(ds):
    q = ds.by_id[1]
    lines = ie.question_lines(q)
    assert lines[0] == ("What do I most often eat?\n", "question")
    assert lines[1] == ("\tA. Pancake\n", "option")
    assert lines[-1] == ("\tD. Dumplings\n", "option")
    assert ie.question_lines(q, with_model=True)[-1][1] == "model_none"
    q.pred = ie.Prediction(letter="B", raw="Answer: B\nbecause", details=["256 frames"])
    lines = ie.question_lines(q, with_model=True)
    assert ("▸\tB. Rice   ← model\n", "picked") in lines
    assert ("Model answered B (the answer key is private)\n", "model_plain") in lines
    assert ("raw output: Answer: B because\n", "raw") in lines
    assert ("256 frames\n", "raw") in lines
    q.pred = ie.Prediction(letter=None, raw="x" * 50, submitted="A", error="cut")
    lines = ie.question_lines(q, max_raw=20)
    assert ("Model gave no option letter (submitted as A)\n", "model_none") in lines
    assert ("raw output: " + "x" * 17 + "...\n", "raw") in lines
    assert ("error: cut\n", "warn") in lines
    assert ie.meta_text(q).startswith("id 1  |  Activity Pattern (behaviour memory)")


def test_video_lines_and_days():
    times = [DAY + 36000 + s for s in range(100)] + [
        2 * DAY + 32400 + s for s in range(50)
    ]
    lines = ie.video_lines(times, 2 * DAY + 43200, 10)
    text = "".join(t for t, _ in lines)
    assert "150 frames, DAY1 10:00:00 to DAY2 09:00:49 (DAY1–DAY2" in text
    assert "the last frame is 2 h 59 min before the query" in text
    assert "a model given 10 frames sees 10, one every 17 s of recording" in text
    assert "sees 150 (all of them)" in "".join(
        t for t, _ in ie.video_lines(times, 0, 256)
    )
    assert ie.video_lines([], 0, 10)[-1][0].startswith("no frames")
    assert ie.day_starts(times) == [(0, 1), (100, 2)]
    assert ie.day_starts([]) == []


def test_resolvers():
    assert ie.resolve_type("ordering") == "Event Ordering"
    assert ie.resolve_type("temporal counting") == "Temporal Counting"
    assert ie.resolve_type("act") == "Activity Pattern"
    with pytest.raises(Exception):  # noqa: B017 (argparse's error type)
        ie.resolve_type("event")  # ordering or linking
    assert ie.resolve_identity("jake") == "A1_JAKE"
    assert ie.resolve_identity("a6") == "A6_SHURE"
    with pytest.raises(Exception):  # noqa: B017
        ie.resolve_identity("bob")


# --------------------------------------------------------------------------- #
# Playback
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "n,k", [(5, 256), (256, 256), (1000, 256), (90001, 1024), (7, 3)]
)
def test_sample_frames_as_egomem_common(n, k):
    """As avp/k8s's egomem_common.uniform, which is within a frame of linspace."""
    np = pytest.importorskip("numpy")
    got = ie.sample_frames(n, k)
    if n <= k:
        assert got == list(range(n))
        return
    assert got == [int(i * (n - 1) / (k - 1)) for i in range(k)]
    lin = np.linspace(0, n - 1, k, dtype=int).tolist()
    assert all(0 <= g - w <= 1 for g, w in zip(got, lin, strict=True))


def test_sample_frames_differs_from_linspace():
    np = pytest.importorskip("numpy")
    assert ie.sample_frames(90001, 1024)[341] == 30000  # 341 * 90000 / 1023 exactly
    assert np.linspace(0, 90000, 1024, dtype=int)[341] == 29999


# 2 recordings with a break: 120 s on DAY1 from 10:00, 120 s on DAY2 from 09:00
TIMES = [DAY + 36000 + s for s in range(120)] + [
    2 * DAY + 32400 + s for s in range(120)
]


def test_playback_skips_by_recording_time():
    pb = Playback(TIMES, n_sampled=8)
    pb.skip(60)
    assert pb.frame == 60
    pb.skip(3600)  # past the end of DAY1's recording: the next frame there is
    assert pb.frame == 120 and ie.fmt_time(pb.t) == "DAY2 09:00:00"
    pb.skip(-1)  # back across the break, to DAY1's last frame
    assert pb.frame == 119
    pb.skip(-600)
    assert pb.frame == 0
    pb.skip(-60)
    assert pb.frame == 0
    pb.to_end()
    assert pb.frame == 239 and pb.at_end


def test_playback_frame_mode():
    pb = Playback(TIMES, n_sampled=8)
    assert pb.sample == [0, 34, 68, 102, 136, 170, 204, 239]
    pb.seek(50)
    pb.set_frame_mode(True)
    assert (pb.si, pb.frame) == (1, 34)
    pb.skip(1)  # less than a sampled frame away: still moves one
    assert (pb.si, pb.frame) == (2, 68)
    pb.skip(-3600)
    assert pb.frame == 0
    pb.step(3)
    assert pb.frame == 102 and pb.paused
    pb.seek(230)
    assert pb.frame == 239
    pb.play_pause()  # at the end: from the start
    assert pb.frame == 0 and not pb.paused
    pb.advance(100)
    assert pb.frame == 239 and pb.paused
    pb.set_frame_mode(False)
    pb.step(-1)
    assert pb.frame == 238
    for _ in range(20):
        pb.faster()
    assert pb.speed == ie.SPEEDS[-1] and pb.rate == ie.SPEEDS[-1]
    for _ in range(20):
        pb.slower()
    assert pb.speed == 1
    with pytest.raises(ValueError):
        Playback([])


def test_position_text():
    pb = Playback(TIMES, n_sampled=8)
    pb.seek(120)
    t_q = 2 * DAY + 32400 + 3600
    assert ie.position_text(pb, t_q) == (
        "DAY2 09:00:00   (1 h 0 min before the query)   frame 121/240"
    )
    pb.set_frame_mode(True)
    assert ie.position_text(pb, t_q).startswith("sampled frame 5/8   DAY2 09:00:16")


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def test_load(ann, pool, tmp_path):
    args = ie.parse_args(
        [
            "--ann",
            str(ann),
            "--egolife",
            str(pool),
            "--type",
            "ordering",
            "--question",
            "5",
        ]
    )
    ds, flt, q, k = ie.load(args)
    assert flt == Filter(None, "Event Ordering", None)
    assert q is ds.by_id[5] and k == ie.N_SAMPLED and ds.frames.found
    args = ie.parse_args(["--ann", str(ann), "--result", "wrong"])
    with pytest.raises(ValueError, match="generation file"):
        ie.load(args)
    run = tmp_path / "run"
    write_jsonl(
        run / "predictions.jsonl", [{"example_id": 1, "pred": "A", "num_frames": 1024}]
    )
    _, _, _, k = ie.load(ie.parse_args([str(run), "--ann", str(ann)]))
    assert k == 1024
    _, _, _, k = ie.load(ie.parse_args([str(run), "--ann", str(ann), "--frames", "32"]))
    assert k == 32


# --------------------------------------------------------------------------- #
# GUI
# --------------------------------------------------------------------------- #
def keys(app) -> SimpleNamespace:
    return SimpleNamespace(
        **{k.strip("<>").replace("-", "_"): f for k, f in app.keys.items()}
    )


def test_gui_browse_and_play(tk_root, ds):
    pytest.importorskip("cv2")
    app = ie.App(tk_root, ds)
    tree = app.picker_tree
    assert list(tree.get_children()) == GROUPS
    assert tree.item(GROUPS[1])["values"][2] == "Ordering ×2, Activity"
    assert app.count_lbl.cget("text") == "3 groups, 5 questions"

    app.open_group(GROUPS[1], ds.by_id[1])
    assert app.group == GROUPS[1] and app.q_index == 2
    pb = app.pb
    assert pb is not None and pb.n_frames == 8 and pb.at_end  # opens at the query
    assert app.time_lbl.cget("text").startswith("DAY2 09:00:02")
    assert app.path_lbl.cget("text").endswith("02.jpg")
    k = keys(app)
    k.Home()
    assert pb.frame == 0
    k.Right()  # +1 min: past DAY1's recording, to DAY2
    assert pb.frame == 5
    k.comma()
    assert pb.frame == 4
    k.KeyPress_f()
    assert pb.frame_mode and app.frame_var.get()
    k.Up()
    assert app.q_index == 1
    assert app.qtree.selection() == ("1",)
    panel = app.text.get("1.0", "end")
    assert "Which came first?" in panel and "8 frames, DAY1" in panel
    k.space()
    assert not pb.paused
    app.advance(100)
    assert pb.paused and pb.at_end
    k.Next()  # the next group: A2_ALICE has no frames in the pool
    assert app.group == GROUPS[2] and app.pb is None
    assert "No frames of A2_ALICE" in app.video_msg
    k.space()  # nothing to play: no error
    k.Escape()
    assert app.group is None and tree.selection() == (GROUPS[2],)

    app.set_filter(Filter(qtype="Temporal Counting"))
    assert list(tree.get_children()) == [GROUPS[0]]
    app.open_group(GROUPS[0])
    assert [q.id for q in app.questions] == [3] and app.pb and app.pb.n_frames == 3
    app.close_group()


def test_gui_with_generations_and_no_frames(tk_root, ann, tmp_path):
    ds = Dataset(ann, FrameSource(tmp_path / "none"))
    run = tmp_path / "run"
    write_jsonl(
        run / "predictions.jsonl", [{"example_id": 1, "pred": None, "submitted": "A"}]
    )
    ds.attach(Generations(run))
    app = ie.App(tk_root, ds, Filter(result="unparsed"))
    assert list(app.picker_tree.get_children()) == [GROUPS[1]]
    assert app._vars["model"].get() == "unparsed"
    assert app.picker_tree.item(GROUPS[1])["values"][3] == "0/1"
    app.open_group(GROUPS[1])
    assert app.pb is None and app.video_msg.startswith("No frames: no EgoLife frames")
    assert app.qtree.item("0")["values"][1] == "? → A"
    assert "Model gave no option letter (submitted as A)" in app.text.get("1.0", "end")
    app.close_group()
