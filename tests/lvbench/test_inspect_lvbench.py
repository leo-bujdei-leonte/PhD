"""Tests for lvbench/inspect_lvbench.py.  Run with `pytest` from the repo root."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lvbench"))

import inspect_lvbench as il
from inspect_lvbench import Dataset, Filter, Playback, Question

FPS = 10
N_FRAMES = 60  # the synthetic video is 6 s long
LEVEL = 4  # frame i is filled with grey level i * LEVEL
K = 3  # model frames in most tests: frames 0, 29 and 59 of the synthetic video


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def qa(uid, question, options, answer, types, ref) -> dict:
    """A question as video_info.meta.jsonl has it: options in the text."""
    text = question + "".join(f"\n({l}) {o}" for l, o in zip("ABCD", options))
    return {
        "uid": uid,
        "question": text,
        "answer": answer,
        "question_type": types,
        "time_reference": ref,
    }


OPTS = ["a", "b", "c", "d"]
RECORDS = [  # a line per video, not in category order
    {
        "key": "vidSport001",
        "type": "sport",
        "video_info": {"duration_minutes": 0.1, "fps": 10.0, "resolution": {"width": 64, "height": 48}},
        "qa": [
            qa(1, "What colour is the screen?", ["Grey", "Red", "Blue", "Green"], "A", ["entity recognition", "temporal grounding"], "00:04-00:04"),
            qa("2", "What happens first?", ["x", "y", "z", "w"], "B", ["event understanding"], "00:01-00:02"),
            qa("3", "Why does it fade?", OPTS, "D", ["reasoning"], "00:05-00:03"),
            qa("4", "Summarise the video.", OPTS, "C", ["summarization"], "None-None"),
        ],
    },
    {
        "key": "vidTvShow01",
        "type": "tv",
        "video_info": {"duration_minutes": 125, "fps": 25, "resolution": {"width": 1280, "height": 720}},
        "qa": [
            qa("20", "When does the host leave?", OPTS, "C", ["temporal grounding", "event understanding"], "101:23-102:00"),
            qa("21", "What is the show about?", OPTS, "B", ["summarization"], "00:10-05:00"),
        ],
    },
    {
        "key": "vidCartoon1",
        "type": "cartoon",
        "video_info": {"duration_minutes": 30, "fps": 24},
        "qa": [qa("10", "What is drawn?", ["a cat", "a dog", "a car", "a tree"], "A", ["key information retrieval"], "10:00-10:30")],
    },
]  # fmt: skip
KEYS = ["vidCartoon1", "vidSport001", "vidTvShow01"]  # by category
UIDS = ["1", "2", "3", "4", "10", "20", "21"]
SPORT_UIDS = ["2", "3", "1", "4"]  # by time reference, the one without last


def write_video(path: Path) -> list[float]:
    """Write a video whose frames are flat grey levels.

    Returns each frame's mean as decoded sequentially, the reference for "frame
    i" (OpenCV's mp4v writer shifts the content by a frame, so comparing with
    what was written would test the encoder, not the reader).
    """
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (64, 48))
    assert out.isOpened()
    for i in range(N_FRAMES):
        out.write(np.full((48, 64, 3), i * LEVEL, np.uint8))
    out.release()
    cap = cv2.VideoCapture(str(path))
    means = []
    while (frame := cap.read()[1]) is not None:
        means.append(float(frame.mean()))
    cap.release()
    assert len(means) == N_FRAMES
    assert min(b - a for a, b in itertools.pairwise(means)) > 1  # frames tell apart
    return means


def frame_index(frame, means: list[float]) -> int:
    m = float(frame.mean())
    return min(range(len(means)), key=lambda i: abs(means[i] - m))


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory) -> SimpleNamespace:
    """LVBench data folder + videos folder.

    vidSport001 (6 s, 10 fps): a real video, stored as video2dataset does (a
    numbered file whose .json sidecar holds the url). vidCartoon1: named as
    yt-dlp does, but not a video. vidTvShow01 (2 h 05 min): no file. Two more
    numbered files are no LVBench video.
    """
    base = tmp_path_factory.mktemp("lvbench")
    root = base / "LVBench" / "data"
    root.mkdir(parents=True)
    lines = "".join(json.dumps(r) + "\n" for r in RECORDS)
    (root / il.META_FILE).write_text(lines, encoding="utf-8")
    videos = base / "videos"
    shard = videos / "00000"
    shard.mkdir(parents=True)
    sport = shard / "000000000.mp4"
    means = write_video(sport)
    url = "https://www.youtube.com/watch?v=vidSport001&t=3"
    side = {"url": url, "key": "000000000", "status": "success"}
    (shard / "000000000.json").write_text(json.dumps(side))
    (shard / "000000001.mp4").write_bytes(b"not a video")
    (shard / "000000001.json").write_text(json.dumps({"url": "https://youtu.be/notInBench1"}))  # fmt: skip
    (shard / "000000002.MP4").write_bytes(b"not a video")
    (shard / "000000002.json").write_text("not json")
    cartoon = videos / "Some title [vidCartoon1].mp4"
    cartoon.write_bytes(b"not a video")
    (videos / "readme.txt").write_text("hi")
    return SimpleNamespace(
        root=root, videos=videos, sport=sport, cartoon=cartoon, means=means
    )


@pytest.fixture
def ds(data_dir) -> Dataset:
    return Dataset(data_dir.root, data_dir.videos, K)


def uids(qs: list[Question]) -> list[str]:
    return [q.uid for q in qs]


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def test_dataset_groups_questions_by_video(ds, data_dir):
    assert ds.path == data_dir.root / il.META_FILE
    assert ds.video_order() == KEYS
    assert sorted(ds.by_uid, key=il._uid_key) == UIDS
    assert len(ds.questions) == len(UIDS)
    assert uids(ds.video_questions("vidSport001")) == SPORT_UIDS
    assert uids(ds.video_questions("vidTvShow01")) == ["21", "20"]
    assert ds.video_questions("nope") == []
    assert ds.n_sampled == K


def test_question_fields(ds):
    q = ds.by_uid["1"]  # an int uid in the file
    assert (q.key, q.category, q.answer) == ("vidSport001", "sport", "A")
    assert q.question == "What colour is the screen?"
    assert q.options == [("A", "Grey"), ("B", "Red"), ("C", "Blue"), ("D", "Green")]
    assert q.qtypes == ("entity recognition", "temporal grounding")
    assert q.types_text() == "ER+TG" and q.letters == "ABCD"
    assert (q.time_reference, q.start, q.end, q.window) == (
        "00:04-00:04",
        4.0,
        4.0,
        (4.0, 5.0),
    )
    assert q.pred is None


def test_question_window():
    assert Question.from_json({"time_reference": "00:05-00:03"}, "k", "c").window == (
        3.0,
        6.0,
    )  # ends before it starts: read the other way round
    assert Question.from_json({"time_reference": "None-None"}, "k", "c").window is None
    assert Question.from_json({}, "k", "c").window is None
    q = Question.from_json({"time_reference": "12:01-None"}, "k", "c")
    assert q.window == (721.0, 722.0)


def test_question_from_a_row_with_an_options_list():
    d = {"uid": 5, "question": "Q?", "options": ["x", "y"], "answer": "B"}
    q = Question.from_json(d | {"question_type": "reasoning"}, "k", "c")
    assert q.options == [("A", "x"), ("B", "y")] and q.letters == "AB"
    assert q.qtypes == ("reasoning",) and q.uid == "5"
    assert Question.from_json({}, "k", "c").letters == "ABCD"  # no options


def test_split_options():
    text = "First line\nsecond line\n(A) one\ncontinued\n(B)two\n  (C)  three "
    assert il.split_options(text) == (
        "First line\nsecond line",
        [("A", "one continued"), ("B", "two"), ("C", "three")],
    )
    assert il.split_options("No options?") == ("No options?", [])
    assert il.split_options("") == ("", [])


def test_parse_clock_and_time_reference():
    assert il.parse_clock("00:15") == 15.0
    assert il.parse_clock("101:23") == 6083.0  # minutes past 59
    assert il.parse_clock("1:02:03") == 3723.0
    assert il.parse_clock("42") == 42.0
    for bad in ("None", "", "1:2:3:4", "-5", "a:00", "nan"):
        assert il.parse_clock(bad) is None, bad
    assert il.parse_time_reference("101:23-102:00") == (6083.0, 6120.0)
    assert il.parse_time_reference("12:01-None") == (721.0, 721.0)
    assert il.parse_time_reference("12:01") == (721.0, 721.0)
    assert il.parse_time_reference("None-12:01") == (None, None)
    assert il.parse_time_reference("None-None") == (None, None)


def test_video_info(ds):
    v = ds.videos["vidTvShow01"]
    assert (v.category, v.duration, v.fps, v.n_frames) == ("tv", 7500.0, 25.0, 187500)
    assert v.resolution() == "1280×720"
    assert v.url == "https://www.youtube.com/watch?v=vidTvShow01"
    assert ds.videos["vidSport001"].n_frames == N_FRAMES
    assert ds.videos["vidCartoon1"].resolution() == ""  # none given
    bare = il.Video.from_json({"key": "x", "video_info": "?", "qa": [{}, 3]})
    assert (bare.duration, bare.fps, bare.n_frames, len(bare.questions)) == (
        None,
        None,
        None,
        1,
    )


def test_dataset_merges_repeated_videos(tmp_path):
    lines = [
        {"key": "v", "type": "tv", "qa": [qa("2", "?", OPTS, "A", [], "00:09")]},
        {"key": "v", "type": "tv", "qa": [qa("1", "?", OPTS, "A", [], "00:05")]},
    ]
    p = tmp_path / "meta.jsonl"
    p.write_text("\n".join(json.dumps(d) for d in lines))
    assert uids(Dataset(p).video_questions("v")) == ["1", "2"]


def lmms_row(uid, video, ref, **extra) -> dict:
    """A question as lmms-eval's copy (lmms-eval/LVBench) has it."""
    d = qa(uid, "Q?", ["a", "b"], "A", ["reasoning"], ref)
    return d | {"video_path": f"{video}.mp4", "type": "sport", "key": video} | extra


def test_dataset_from_lmms_eval_rows(tmp_path):
    rows = [
        lmms_row("7", "vidA0000001", "00:01-00:02"),
        lmms_row("8", "vidB0000001", "00:00-00:01", key=None, type="tv"),
        lmms_row("6", "vidA0000001", "00:00-00:01"),
    ]
    p = tmp_path / "rows.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    d = Dataset(p)
    assert list(d.videos) == ["vidA0000001", "vidB0000001"]  # key from video_path
    assert uids(d.video_questions("vidA0000001")) == ["6", "7"]
    assert d.videos["vidB0000001"].category == "tv"
    assert d.videos["vidA0000001"].duration is None  # no video_info
    assert {q.n_seen for q in d.questions} == {None}


def test_dataset_from_parquet(tmp_path, monkeypatch):
    class Array(list):  # what pandas gives for a list column
        def tolist(self) -> list:
            return list(self)

    rows = [lmms_row("7", "vidA0000001", "00:01-00:02")]
    rows[0]["question_type"] = Array(["reasoning", "summarization"])
    frame = SimpleNamespace(to_dict=lambda orient: rows if orient == "records" else 0)
    pandas = SimpleNamespace(read_parquet=lambda path: frame)
    monkeypatch.setitem(sys.modules, "pandas", pandas)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "train-00000-of-00001.parquet").write_bytes(b"")
    d = Dataset(tmp_path)  # found in data/, as lmms-eval's copy lays it out
    assert d.path.name == "train-00000-of-00001.parquet"
    assert d.by_uid["7"].qtypes == ("reasoning", "summarization")

    monkeypatch.setitem(sys.modules, "pandas", None)  # not installed
    with pytest.raises(ValueError, match="needs pandas"):
        Dataset(tmp_path)


def test_read_records_json_list(tmp_path):
    p = tmp_path / "meta.json"
    p.write_text(json.dumps([RECORDS[2], "junk"]))
    assert il.read_records(p) == [RECORDS[2]]
    p.write_text(json.dumps(RECORDS[2]))
    assert il.read_records(p) == [RECORDS[2]]


def test_dataset_missing_or_empty(tmp_path):
    with pytest.raises(FileNotFoundError, match=il.META_FILE):
        Dataset(tmp_path)
    with pytest.raises(FileNotFoundError, match=il.META_FILE):
        Dataset(tmp_path / "nope")
    (tmp_path / il.META_FILE).write_text("\n")
    with pytest.raises(ValueError, match="No LVBench questions"):
        Dataset(tmp_path)


def test_index_videos(ds, data_dir):
    assert ds.files == {"vidSport001": data_dir.sport, "vidCartoon1": data_dir.cartoon}
    assert ds.video_path("vidSport001") == data_dir.sport
    assert ds.video_path("vidTvShow01") is None
    assert il.index_videos(None, KEYS) == {}
    assert il.index_videos(data_dir.videos / "nope", KEYS) == {}
    assert Dataset(data_dir.root).files == {}  # no videos folder


def test_video_key(tmp_path):
    keys = {"vidTvShow01", "vidSport001"}
    assert il.video_key(tmp_path / "vidTvShow01.webm", keys) == "vidTvShow01"
    assert il.video_key(tmp_path / "A b [vidTvShow01].mp4", keys) == "vidTvShow01"
    assert il.video_key(tmp_path / "A b [vidNotHere1].mp4", keys) is None
    v = tmp_path / "000000003.mp4"
    side = v.with_suffix(".json")
    assert il.video_key(v, keys) is None  # no sidecar
    side.write_text(json.dumps({"yt_meta_dict": {"info": {"id": "vidSport001"}}}))
    assert il.video_key(v, keys) == "vidSport001"
    side.write_text(json.dumps({"url": "https://youtu.be/vidTvShow01?si=x"}))
    assert il.video_key(v, keys) == "vidTvShow01"
    side.write_text("[1]")
    assert il.video_key(v, keys) is None


def test_resolve(ds):
    assert ds.resolve("vidSport001") == "vidSport001"
    assert ds.resolve("vidS") == "vidSport001"
    assert ds.resolve("https://www.youtube.com/watch?v=vidTvShow01") == "vidTvShow01"
    assert ds.resolve("vidCartoon1.mp4") == "vidCartoon1"
    with pytest.raises(ValueError, match="ambiguous"):
        ds.resolve("vid")
    with pytest.raises(ValueError, match="No video"):
        ds.resolve("nope")


def test_type_and_category_counts(ds):
    assert ds.type_counts() == {
        "entity recognition": 1,
        "event understanding": 2,
        "key information retrieval": 1,
        "temporal grounding": 2,
        "reasoning": 1,
        "summarization": 2,
    }
    assert ds.category_counts() == {"sport": 1, "tv": 1, "cartoon": 1}


def test_filter(ds):
    def kept(flt: Filter) -> list[str]:
        return sorted((q.uid for q in ds.questions if flt.keep(q)), key=il._uid_key)

    assert kept(Filter()) == UIDS
    assert kept(Filter(category="tv")) == ["20", "21"]
    assert kept(Filter(qtype="temporal grounding")) == ["1", "20"]  # either type
    assert kept(Filter(coverage="seen")) == ["2", "3"]
    assert kept(Filter(coverage="unseen")) == ["1", "10", "20", "21"]  # not 4: no ref
    assert kept(Filter("sport", None, "unseen")) == ["1"]
    assert Filter().describe() == ""
    assert Filter("sport", "reasoning", "unseen", "wrong").describe() == (
        "sport, reasoning, time ref. without model frames, model wrong"
    )
    assert Filter(coverage="seen").describe() == "time ref. with model frames"


def test_video_rows(ds, data_dir):
    rows = {r.key: r for r in il.video_rows(ds, Filter())}
    assert list(rows) == KEYS
    r = rows["vidSport001"]
    assert (r.category, r.n_questions, r.n_seen, r.duration, r.resolution) == (
        "sport",
        4,
        2,
        6.0,
        "64×48",
    )
    assert r.has_video and r.score is None
    assert not rows["vidTvShow01"].has_video
    assert rows["vidCartoon1"].has_video  # the file exists, even if it doesn't decode
    unseen = il.video_rows(ds, Filter(coverage="unseen"))
    assert [(r.key, r.n_questions, r.n_seen) for r in unseen] == [
        ("vidCartoon1", 1, 0),
        ("vidSport001", 1, 0),
        ("vidTvShow01", 2, 0),
    ]
    assert il.video_rows(ds, Filter(category="live")) == []


# --------------------------------------------------------------------------- #
# Frames a model gets, and the time references they fall in
# --------------------------------------------------------------------------- #
def test_sample_frames_matches_lmms_eval_linspace():
    np = pytest.importorskip("numpy")
    for k in (1, 2, 3, 8, 32, 64):
        for n in range(1, 2000):
            want = np.linspace(0, n - 1, k, dtype=int).tolist()
            assert il.sample_frames(n, k) == want, (n, k)
    for n in (43200, 107850, 187500, 209790):  # LVBench-sized videos
        for k in (32, 64, 128, 256):
            want = np.linspace(0, n - 1, k, dtype=int).tolist()
            assert il.sample_frames(n, k) == want, (n, k)


def test_sample_frames_examples():
    assert il.sample_frames(N_FRAMES, K) == [0, 29, 59]
    assert il.sample_frames(N_FRAMES, 4) == [0, 19, 39, 59]
    short = il.sample_frames(5)  # fewer frames than samples: repeats
    assert len(short) == 32 and sorted(set(short)) == [0, 1, 2, 3, 4]
    assert il.sample_frames(0) == [0] * 32
    assert il.sample_frames(100, 0) == []


def test_window_frames(ds):
    frames = {u: il.window_frames(ds.by_uid[u], FPS, N_FRAMES) for u in SPORT_UIDS}
    assert frames == {"2": (10, 29), "3": (30, 59), "1": (40, 49), "4": None}
    q20 = ds.by_uid["20"]
    assert il.window_frames(q20, 25, 187500) == (152075, 153024)
    assert il.window_frames(q20, 25, 25 * 600) is None  # past the end
    assert il.window_frames(q20, 0, 187500) is None
    q = Question.from_json({"time_reference": "00:15-00:15"}, "k", "c")
    assert il.window_frames(q, 24, 10**6) == (360, 383)  # whole frames: no float slop
    fps = 30000 / 1001  # 29.97: the frames shown from 15 s to 16 s
    first, last = il.window_frames(q, fps, 10**6)
    assert (first - 1) / fps < 15 <= first / fps
    assert last / fps < 16 <= (last + 1) / fps


def test_frames_in():
    assert il.frames_in([0, 29, 59], (10, 29)) == [1]
    assert il.frames_in([0, 29, 59], (30, 58)) == []
    assert il.frames_in([0, 29, 59], (0, 59)) == [0, 1, 2]
    assert il.frames_in([0, 0, 1, 1], (0, 0)) == [0, 1]  # repeats count apart


def test_nearest_frame():
    assert il.nearest_frame([0, 29, 59], (40, 49)) == 2  # 10 after, not 11 before
    assert il.nearest_frame([0, 29, 59], (30, 40)) == 1
    assert il.nearest_frame([0, 20, 40], (25, 35)) == 1  # a tie: the earlier
    assert il.nearest_frame([0, 0, 1, 1], (3, 4)) == 2  # first of repeated frames


def test_count_seen(ds):
    seen = {q.uid: q.n_seen for q in ds.questions}
    assert seen == {"2": 1, "3": 1, "1": 0, "4": None, "20": 0, "21": 0, "10": 0}
    qs = ds.video_questions("vidTvShow01")
    il.count_seen(qs, 25, 187500, 32)
    assert [q.n_seen for q in qs] == [1, 0]  # 21 holds frame #2 of 32, 20 none
    il.count_seen(qs, None, 187500, 32)
    assert [q.n_seen for q in qs] == [None, None]


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
def test_question_lines(ds):
    assert il.question_lines(ds.by_uid["2"]) == [
        ("What happens first?\n", "question"),
        ("\t(A) x\n", "option"),
        ("✓\t(B) y   ← correct\n", "correct"),
        ("\t(C) z\n", "option"),
        ("\t(D) w\n", "option"),
    ]
    assert il.question_lines(ds.by_uid["2"], with_model=True)[-1] == (
        "Model: no answer for this question\n",
        "model_none",
    )


def test_question_lines_odd_questions():
    q = Question.from_json({"question": "?\n(A) a\n(B) b", "answer": "E"}, "k", "c")
    tags = [tag for _, tag in il.question_lines(q)]
    assert tags == ["question", "option", "option", "warn"]  # E is no option
    q = Question.from_json({"question": "Free text?", "answer": "yes"}, "k", "c")
    assert il.question_lines(q) == [
        ("Free text?\n", "question"),
        ("Answer: yes\n", "answer"),
    ]


def test_window_lines(ds):
    head = ("Time reference\n", "section")
    q1, q2, q3, q4 = (ds.by_uid[u] for u in ("1", "2", "3", "4"))
    assert il.window_lines(q2, FPS, N_FRAMES, K) == [
        head,
        ("00:01-00:02  (2 s)\n", "window"),
        ("1 of the 3 model frames falls in it: #2\n", "seen"),
    ]
    assert il.window_lines(q3, FPS, N_FRAMES, 4) == [
        head,
        ("00:05-00:03  (3 s)\n", "window"),
        ("note: it ends before it starts; read as 00:03-00:05\n", "warn"),
        ("2 of the 4 model frames fall in it: #3-#4\n", "seen"),
    ]
    unseen = "none of the 3 model frames fall in it: the nearest, #3 at 00:05, is 1 s after it\n"  # fmt: skip
    assert il.window_lines(q1, FPS, N_FRAMES, K)[-1] == (unseen, "unseen")
    assert il.window_lines(q4, FPS, N_FRAMES, K) == [
        head,
        ("'None-None' is not a time\n", "dim"),
    ]
    no_ref = Question.from_json({}, "k", "c")
    assert il.window_lines(no_ref, FPS, N_FRAMES, K) == [head, ("none\n", "dim")]
    assert il.window_lines(q2, None, None, K) == [
        head,
        ("00:01-00:02  (2 s)\n", "window"),
    ]  # unknown fps: nothing to count


def test_window_lines_long_video(ds):
    q20 = ds.by_uid["20"]
    unseen = "none of the 32 model frames fall in it: the nearest, #26 at 1:40:48, is 35 s before it\n"  # fmt: skip
    assert il.window_lines(q20, 25, 187500, 32)[1:] == [
        ("101:23-102:00  =  1:41:23-1:42:00  (38 s)\n", "window"),
        (unseen, "unseen"),
    ]
    assert il.window_lines(q20, 25, 25 * 600, 32)[-1] == (
        "past the end of the video (10:00)\n",
        "warn",
    )
    unseen = "none of the 3 model frames fall in it: the nearest, #1 at 00:00, is 10 s before it\n"  # fmt: skip
    assert il.window_lines(ds.by_uid["21"], 25, 187500, K)[1:] == [
        ("00:10-05:00  (4 min 51 s)\n", "window"),
        (unseen, "unseen"),
    ]


def test_video_lines(ds, data_dir):
    v = ds.videos["vidTvShow01"]
    assert il.video_lines(v, None, None, data_dir.videos) == [
        ("Video\n", "section"),
        ("tv  |  2:05:00  |  25 fps  |  1280×720\n", "dim"),
        ("https://www.youtube.com/watch?v=vidTvShow01\n", "dim"),
        (f"no video file for vidTvShow01 under {data_dir.videos}\n", "warn"),
    ]
    v = ds.videos["vidCartoon1"]
    assert il.video_lines(v, data_dir.cartoon, None, None)[1:] == [
        ("cartoon  |  30:00  |  24 fps\n", "dim"),
        ("https://www.youtube.com/watch?v=vidCartoon1\n", "dim"),
        (f"{data_dir.cartoon}\n", "dim"),
    ]
    reader = SimpleNamespace(n_frames=60, fps=10.0, width=64, height=48)
    lines = il.video_lines(ds.videos["vidSport001"], data_dir.sport, reader, None)
    assert lines[-1] == ("file: 00:06  |  10 fps  |  64×48\n", "dim")


def test_meta_text_and_cells(ds):
    assert il.meta_text(ds.by_uid["1"]) == (
        "uid 1  |  entity recognition (ER), temporal grounding (TG)  |  sport"
    )
    q = Question.from_json({"uid": 9, "question_type": ["new"]}, "k", "cartoon")
    assert il.meta_text(q) == "uid 9  |  new  |  cartoon"
    q = Question.from_json({"uid": 9}, "k", "cartoon")
    assert il.meta_text(q) == "uid 9  |  no type  |  cartoon"
    cells = {q.uid: il.seen_cell(q) for q in ds.questions}
    assert cells == {"2": "1", "3": "1", "1": "0", "4": "-", "20": "0", "21": "0", "10": "0"}  # fmt: skip
    ds.by_uid["2"].n_seen = None  # a time reference, but no frame count
    assert il.seen_cell(ds.by_uid["2"]) == "?"
    assert il.model_cell(ds.by_uid["2"]) == ("-", "none")


def test_formatting():
    assert il.fmt_ts(0) == "00:00.0" and il.fmt_ts(-3) == "00:00.0"
    assert il.fmt_ts(75.26) == "01:15.3" and il.fmt_ts(3725.5) == "1:02:05.5"
    assert il.fmt_hms(0) == "00:00" and il.fmt_hms(-1) == "00:00"
    assert il.fmt_hms(59.9) == "00:59" and il.fmt_hms(3600) == "1:00:00"
    assert il.fmt_hms(6083) == "1:41:23"
    assert il.fmt_dur(0.4) == "0 s" and il.fmt_dur(45) == "45 s"
    assert il.fmt_dur(59.6) == "1 min 00 s" and il.fmt_dur(263) == "4 min 23 s"
    assert il.fmt_dur(3660) == "1 h 01 min"
    assert il.pct(None) == "-" and il.pct(0.4567) == "45.7" and il.pct(1, 0) == "100"


# --------------------------------------------------------------------------- #
# Playback
# --------------------------------------------------------------------------- #
@pytest.fixture
def pb() -> Playback:
    return Playback(FPS, N_FRAMES, K)


def test_playback_starts_paused(pb):
    assert pb.paused and pb.frame == 0 and pb.speed == 1.0 and pb.window is None
    assert pb.duration == pytest.approx(6.0)


def test_play_advances_and_pauses_at_the_end(pb):
    assert pb.advance(5) == 0  # paused: nothing happens
    pb.play_pause()
    assert not pb.paused
    assert pb.advance(5) == 5 and pb.t == pytest.approx(0.5)
    assert pb.advance(0) == 5
    assert pb.advance(100) == N_FRAMES - 1 and pb.paused and pb.at_end
    pb.play_pause()  # at the end: play from the start
    assert pb.frame == 0 and not pb.paused


def test_skip_seek_and_step(pb):
    pb.skip(2.0)
    assert pb.frame == 20
    pb.skip(-100)
    assert pb.frame == 0
    pb.skip(100)
    assert pb.frame == N_FRAMES - 1
    pb.seek(-5)
    assert pb.frame == 0
    pb.play_pause()
    pb.step(1)
    assert pb.paused and pb.frame == 1


def test_speed_limits(pb):
    for _ in range(10):
        pb.slower()
    assert pb.speed == 0.25
    for _ in range(10):
        pb.faster()
    assert pb.speed == 16.0


def test_end_at_and_bad_input(pb):
    pb.play_pause()
    pb.advance(52)
    pb.end_at(49)  # the decoder has no frames past 49
    assert pb.n_frames == 50 and pb.frame == 49 and pb.paused
    assert Playback(0.0, 10).fps == 30.0
    assert Playback(float("nan"), 10).fps == 30.0
    assert Playback(10, 0).n_frames == 1


def test_goto_window_pauses_at_its_start(pb):
    pb.play_pause()
    pb.goto_window((10, 29))
    assert (pb.window, pb.frame, pb.paused) == ((10, 29), 10, True)
    pb.seek(40)
    pb.goto_window(None)  # a question without a time reference
    assert (pb.window, pb.frame, pb.paused) == (None, 40, True)


def test_play_stops_at_the_end_of_the_window(pb):
    pb.goto_window((10, 29))
    pb.play_pause()
    assert pb.advance(15) == 25 and not pb.paused
    assert pb.advance(15) == 29 and pb.paused  # not 40
    pb.play_pause()  # at its end: Play goes on
    assert pb.advance(5) == 34 and not pb.paused
    pb.seek(0)  # from before the window: in it, then stopped at its end
    assert pb.advance(15) == 15
    assert pb.advance(30) == 29 and pb.paused


def test_frame_mode_goto_window(pb):
    pb.set_frame_mode(True)  # sampled frames 0, 29, 59
    pb.goto_window((10, 29))
    assert (pb.si, pb.frame) == (1, 29)  # its first sampled frame
    pb.goto_window((30, 58))
    assert (pb.si, pb.frame) == (1, 29)  # none in it: the nearest
    pb.goto_window((40, 49))
    assert pb.frame == 59
    pb.goto_window((10, 29))
    pb.play_pause()
    assert pb.advance(1) == 59  # frame mode doesn't stop at the window's end
    assert pb.paused and pb.at_end


def test_hint_text(pb):
    assert il.hint_text(pb) == ""
    pb.goto_window((10, 29))
    assert il.hint_text(pb) == "in the question's time reference: Play stops at its end"
    pb.seek(29)
    assert il.hint_text(pb) == "at the end of the question's time reference"
    pb.seek(40)
    assert il.hint_text(pb) == "outside the question's time reference (g: to its start)"
    pb.set_frame_mode(True)  # snaps to 29
    assert il.hint_text(pb) == "in the question's time reference"
    pb.seek(59)
    assert il.hint_text(pb) == (
        "outside the question's time reference (g: to its first model frame)"
    )
    pb.goto_window((40, 49))
    assert il.hint_text(pb) == "no model frame falls in the question's time reference"


def test_frame_mode_snaps_steps_and_plays_a_slideshow():
    p = Playback(FPS, 311)  # 32 sampled frames: 0, 10, ..., 310 (1 s apart)
    p.seek(26)
    p.set_frame_mode(True)
    assert (p.si, p.frame) == (3, 30)
    p.seek(15)  # halfway: the earlier one
    assert p.frame == 10
    p.skip(5.0)
    assert p.frame == 60
    p.skip(0.2)  # nearest sampled frame is this one: move one anyway
    assert p.frame == 70
    p.step(-2)
    assert p.frame == 50 and p.paused
    assert p.rate == il.SLIDE_FPS
    p.play_pause()
    assert p.advance(3) == 80
    p.set_frame_mode(False)
    assert p.rate == FPS


def test_position_text():
    p = Playback(FPS, 311)
    p.set_frame_mode(True)
    p.step(2)
    assert il.position_text(p) == (
        "sampled frame 3/32   (video frame 20, 00:02.0 / 00:31.1)"
    )
    p.set_frame_mode(False)
    p.step(1)
    assert il.position_text(p) == "00:02.1 / 00:31.1   frame 21"


# --------------------------------------------------------------------------- #
# Video decoding
# --------------------------------------------------------------------------- #
def test_video_reader_random_access(data_dir):
    r = il.VideoReader(data_dir.sport)
    try:
        assert (r.fps, r.n_frames, r.width, r.height) == (FPS, N_FRAMES, 64, 48)
        means = data_dir.means
        for idx in [0, 1, 2, 10, 59, 5, 40, 41, 0, 0]:  # hops, seeks, repeats
            assert frame_index(r.read(idx), means) == idx
        r.GRAB_LIMIT = 3  # force far forward jumps to seek
        for idx in [10, 30, 31, 35]:
            assert frame_index(r.read(idx), means) == idx
        assert r.read(N_FRAMES) is None
        assert frame_index(r.read(3), means) == 3  # recovers after a failed read
    finally:
        r.close()


def test_video_reader_bad_files(data_dir, tmp_path):
    with pytest.raises(RuntimeError):
        il.VideoReader(tmp_path / "nope.mp4")
    with pytest.raises(RuntimeError):
        il.VideoReader(data_dir.cartoon)


def test_frame_to_photo_keeps_aspect(tk_root):
    np = pytest.importorskip("numpy")
    img = il.frame_to_photo(np.zeros((100, 200, 3), np.uint8), 400, 400, tk_root)
    assert (img.width(), img.height()) == (400, 200)


# --------------------------------------------------------------------------- #
# GUI
# --------------------------------------------------------------------------- #
def panel_text(app: il.App) -> str:
    return app.text.get("1.0", "end")


def shown_frame(app: il.App, means: list[float]) -> int:
    assert app.reader is not None
    return frame_index(app.reader.frame, means)


def row_values(app: il.App, key: str) -> list[str]:
    return [str(v) for v in app.picker_tree.item(key, "values")]


def qtree_values(app: il.App) -> list[list[str]]:
    tree = app.qtree
    return [[str(v) for v in tree.item(i, "values")] for i in tree.get_children()]


def widgets(w, cls: str) -> list:
    out = []
    for c in w.winfo_children():
        if c.winfo_class() == cls:
            out.append(c)
        out += widgets(c, cls)
    return out


def label_texts(w) -> list[str]:
    return [str(lbl.cget("text")) for lbl in widgets(w, "TLabel")]


def canvas_items(c, kind: str, fill: str) -> list[int]:
    return [i for i in c.find_all() if c.type(i) == kind and c.itemcget(i, "fill") == fill]  # fmt: skip


@pytest.fixture
def app(tk_root, ds):
    a = il.App(tk_root, ds)
    yield a
    a.close_video()  # stop the playback timer


def test_app_lists_videos(app, ds):
    tree = app.picker_tree
    assert tree.get_children() == tuple(KEYS)
    assert row_values(app, "vidSport001") == ["sport", "4", "2", "00:06", "64×48", "ok"]
    assert row_values(app, "vidTvShow01") == [
        "tv", "2", "0", "2:05:00", "1280×720", "missing",
    ]  # fmt: skip
    assert row_values(app, "vidCartoon1") == ["cartoon", "1", "0", "30:00", "-", "ok"]
    assert "missing" in tree.item("vidTvShow01", "tags")
    assert tree.heading("#3", "text") == "seen @3f"
    assert tree.selection() == ("vidCartoon1",)
    assert app.count_lbl.cget("text") == "3 videos, 7 questions"
    assert f"{ds.path}   |   3 videos (3 h), 7 questions   |   video files found for 2" in label_texts(app.picker)  # fmt: skip
    assert app.root.title() == "LVBench"


def test_app_filter_bar(app):
    assert [app._vars[n].get() for n in app._vars] == ["all"] * 3
    assert list(app._choices["category"]) == ["all", "cartoon (1)", "sport (1)", "tv (1)"]  # fmt: skip
    assert "temporal grounding (2)" in app._choices["type"]
    assert list(app._choices["time ref."])[1:] == [
        "has some of the 3 model frames",
        "has none of the 3 model frames",
    ]
    app._vars["time ref."].set("has none of the 3 model frames")
    app._on_filter()
    assert app.flt == Filter(coverage="unseen")
    assert app.picker_tree.get_children() == tuple(KEYS)
    assert app.count_lbl.cget("text") == "3 videos, 4 questions"
    app._vars["category"].set("tv (1)")
    app._on_filter()
    assert app.flt == Filter(category="tv", coverage="unseen")
    assert app.picker_tree.get_children() == ("vidTvShow01",)


def test_app_initial_filter_shows_in_the_bar(tk_root, ds):
    a = il.App(tk_root, ds, Filter("sport", "reasoning", "seen"))
    assert [a._vars[n].get() for n in ("category", "type", "time ref.")] == [
        "sport (1)",
        "reasoning (1)",
        "has some of the 3 model frames",
    ]
    assert a.picker_tree.get_children() == ("vidSport001",)


def test_app_time_ref_filter_off_without_frame_counts(tk_root, tmp_path):
    p = tmp_path / "rows.jsonl"
    p.write_text(json.dumps(lmms_row("7", "vidA0000001", "00:01-00:02")))
    a = il.App(tk_root, Dataset(p))  # no video_info, no video files
    boxes = widgets(a.picker, "TCombobox")
    assert [b.instate(["disabled"]) for b in boxes] == [False, False, True]
    assert row_values(a, "vidA0000001")[2:4] == ["-", "-"]
    assert any("none under None: use --videos" in t for t in label_texts(a.picker))


def test_app_opens_a_video_at_its_first_question(tk_root, app, data_dir):
    app.open_video("vidSport001")
    tk_root.update()
    pb = app.pb
    assert pb is not None and pb.n_frames == N_FRAMES and pb.sample == [0, 29, 59]
    assert uids(app.questions) == SPORT_UIDS
    assert (pb.window, pb.frame, pb.paused) == ((10, 29), 10, True)
    assert shown_frame(app, data_dir.means) == 10
    assert app.root.title() == "LVBench | vidSport001"
    assert app.q_header.cget("text") == "Question 1/4"
    assert app.q_meta.cget("text") == "uid 2  |  event understanding (EU)  |  sport"
    text = panel_text(app)
    assert text.startswith("What happens first?\n")
    assert "✓\t(B) y   ← correct\n" in text
    assert "Time reference\n00:01-00:02  (2 s)\n1 of the 3 model frames falls in it: #2\n" in text  # fmt: skip
    assert "Video\nsport  |  00:06  |  10 fps  |  64×48\n" in text
    assert f"{data_dir.sport}\nfile: 00:06  |  10 fps  |  64×48\n" in text
    assert app.qtree.selection() == ("0",)
    assert app.qtree.heading("#4", "text") == "@3f"
    assert qtree_values(app) == [
        ["00:01", "EU", "B", "1", "What happens first?"],
        ["00:03", "Rea", "D", "1", "Why does it fade?"],
        ["00:04", "ER+TG", "A", "0", "What colour is the screen?"],
        ["-", "Sum", "C", "-", "Summarise the video."],
    ]
    assert app.time_lbl.cget("text") == "00:01.0 / 00:06.0   frame 10"
    assert app.hint_lbl.cget("text") == (
        "in the question's time reference: Play stops at its end"
    )
    current = canvas_items(app.timeline, "rectangle", "#bf8700")
    others = canvas_items(app.timeline, "rectangle", "#54aeff")
    assert len(current) == 1 and len(others) == 2  # question 4 has no reference


def test_app_opens_a_video_at_a_question(app):
    app.open_video("vidSport001", "1")
    assert app.q_index == 2 and app.pb is not None and app.pb.frame == 40
    app.open_video("vidSport001", "nope")
    assert app.q_index == 0


def test_app_play_stops_at_the_end_of_the_time_reference(app, data_dir):
    app.open_video("vidSport001")
    pb = app.pb
    assert pb is not None
    app.play_pause()
    assert "Pause" in app.play_btn.cget("text")
    app.advance(15)
    assert pb.frame == 25 and not pb.paused
    app.advance(15)
    assert pb.frame == 29 and pb.paused and shown_frame(app, data_dir.means) == 29
    assert "Play" in app.play_btn.cget("text")
    assert app.hint_lbl.cget("text") == "at the end of the question's time reference"
    app.play_pause()
    app.advance(5)
    assert pb.frame == 34 and not pb.paused
    assert app.hint_lbl.cget("text") == (
        "outside the question's time reference (g: to its start)"
    )
    app.goto_window()
    assert pb.frame == 10 and pb.paused


def test_app_browsing_jumps_to_each_time_reference(tk_root, app, data_dir):
    app.open_video("vidSport001")
    pb = app.pb
    assert pb is not None
    app.browse(1)
    assert (app.q_index, pb.window, pb.frame) == (1, (30, 59), 30)
    assert shown_frame(app, data_dir.means) == 30
    assert "note: it ends before it starts; read as 00:03-00:05" in panel_text(app)
    app.qtree.selection_set("2")  # as if the row was clicked
    tk_root.update()
    assert (app.q_index, pb.frame) == (2, 40)
    assert panel_text(app).startswith("What colour is the screen?")
    assert "the nearest, #3 at 00:05, is 1 s after it" in panel_text(app)
    app.browse(1)  # no time reference: the video stays where it is
    assert (app.q_index, pb.window, pb.frame, pb.paused) == (3, None, 40, True)
    assert "'None-None' is not a time" in panel_text(app)
    assert app.hint_lbl.cget("text") == ""
    assert canvas_items(app.timeline, "rectangle", "#bf8700") == []
    app.browse(5)
    assert app.q_index == 3
    app.browse(-5)
    assert (app.q_index, pb.frame) == (0, 10)


def test_app_counts_model_frames_with_the_video_file(app, ds):
    for q in ds.video_questions("vidSport001"):
        q.n_seen = 0  # as if video_info's frame count were off
    app.refresh_rows()
    assert row_values(app, "vidSport001")[2] == "0"
    app.open_video("vidSport001")
    assert [q.n_seen for q in app.questions] == [1, 1, 0, None]
    app.close_video()
    assert row_values(app, "vidSport001")[2] == "2"
    assert app.picker_tree.selection() == ("vidSport001",)


def test_app_controls(app, data_dir):
    app.open_video("vidSport001")
    pb = app.pb
    assert pb is not None
    app.skip(2.0)
    assert pb.frame == 30 and shown_frame(app, data_dir.means) == 30
    app.step_frames(1)
    assert pb.frame == 31 and shown_frame(app, data_dir.means) == 31
    app.step_frames(-2)
    assert app.time_lbl.cget("text") == "00:02.9 / 00:06.0   frame 29"
    app.faster()
    assert app.speed_lbl.cget("text") == "1.5x"
    app.slower()
    app.slower()
    assert app.speed_lbl.cget("text") == "0.5x"
    app.restart()
    assert pb.frame == 0 and shown_frame(app, data_dir.means) == 0


def test_app_timer_plays_in_real_time(app):
    app.open_video("vidSport001")
    pb = app.pb
    assert pb is not None
    app.play_pause()
    app._last -= 0.3  # 0.3 s passed since Play: 3 frames at 10 fps
    app._tick()
    assert 13 <= pb.frame <= 14 and not pb.paused


def test_app_video_without_file(tk_root, app, data_dir):
    app.open_video("vidTvShow01")
    tk_root.update()
    assert app.pb is None and app.reader is None
    msg = app.video.itemcget(app._msg, "text")
    assert msg == f"No video file for vidTvShow01 under\n{data_dir.videos}"
    assert app.play_btn.instate(["disabled"])
    text = panel_text(app)
    assert text.startswith("What is the show about?")  # 00:10 comes first
    assert "is 10 s before it" in text  # counted with video_info
    assert f"no video file for vidTvShow01 under {data_dir.videos}" in text
    for action in (app.play_pause, app.restart, app.faster, app.goto_window):
        action()  # no-ops without a video
    app.skip(5)
    app.step_frames(1)
    app.toggle_frame_mode()
    app.browse(1)
    assert "1:41:23-1:42:00" in panel_text(app)


def test_app_unreadable_video(app):
    app.open_video("vidCartoon1")
    assert app.pb is None
    assert app.video.itemcget(app._msg, "text").startswith("Could not open video")
    assert panel_text(app).startswith("What is drawn?")


def test_app_filtered_video(tk_root, ds):
    a = il.App(tk_root, ds, Filter(coverage="seen"))
    try:
        a.open_video("vidSport001")
        assert uids(a.questions) == ["2", "3"]
        a.set_filter(Filter(category="tv"))
        a.open_video("vidSport001")  # opened directly: no question passes
        assert a.q_index is None and a.pb is not None and a.pb.window is None
        assert a.q_header.cget("text") == "No questions for this video (tv)"
        assert panel_text(a).startswith("Video\n")
        a.browse(1)
        a.goto_window()
    finally:
        a.close_video()


def test_app_keyboard(app):
    # Synthetic key events don't reach a withdrawn window, so run the bound
    # actions the way the bindings do.
    for seq in app.keys:
        assert app.root.bind(seq), seq

    def press(seq: str) -> None:
        app._on_key(app.keys[seq])

    press("<space>")  # in the video list: ignored
    assert app.key is None
    app.open_video("vidSport001")
    pb = app.pb
    assert pb is not None and pb.frame == 10
    press("<Right>")  # +10 s
    assert pb.frame == N_FRAMES - 1
    press("<Home>")
    assert pb.frame == 0
    press("<Shift-Right>")
    assert pb.frame == N_FRAMES - 1
    press("<Shift-Left>")
    assert pb.frame == 0
    press("<period>")
    press("<period>")
    press("<comma>")
    assert pb.frame == 1
    press("<KeyPress-g>")
    assert pb.frame == 10
    press("<KeyPress-n>")
    assert (app.q_index, pb.frame) == (1, 30)
    press("<Down>")
    assert app.q_index == 2
    press("<Up>")
    press("<KeyPress-p>")
    assert (app.q_index, pb.frame) == (0, 10)
    press("<bracketright>")
    assert pb.speed == 1.5
    press("<bracketleft>")
    assert pb.speed == 1.0
    press("<KeyPress-f>")
    assert pb.frame_mode and pb.frame == 0  # the sampled frame nearest frame 10
    press("<KeyPress-f>")
    assert not pb.frame_mode
    press("<space>")
    assert not pb.paused
    press("<Next>")
    assert app.key == "vidTvShow01" and app.pb is None
    press("<Prior>")
    press("<Prior>")
    press("<Prior>")  # already the first video
    assert app.key == "vidCartoon1"
    press("<Escape>")
    assert app.key is None
    assert app.picker_tree.selection() == ("vidCartoon1",)


def test_app_timeline_click_seeks(app):
    app.open_video("vidSport001")
    pb = app.pb
    assert pb is not None
    x0, x1 = app._tl_x
    app._on_timeline(SimpleNamespace(x=(x0 + x1) / 2))
    app._do_timeline_seek()
    assert abs(pb.frame - (N_FRAMES - 1) / 2) <= 1
    assert pb.window == (10, 29)  # the question's window stays


def test_app_close_and_reopen(app):
    app.open_video("vidSport001")
    app.close_video()
    assert app.key is None and app.pb is None and app.reader is None
    assert app.player is None and app.picker.winfo_manager() == "pack"
    app.open_video("vidSport001")
    assert app.pb is not None and app.pb.frame == 10


def test_app_frame_mode(tk_root, ds, data_dir):
    a = il.App(tk_root, ds, frame_mode=True)
    try:
        a.open_video("vidSport001")
        pb = a.pb
        assert pb is not None and pb.frame_mode and a.frame_var.get()
        assert a.frame_check.cget("text") == "only the 3 model frames (f)"
        assert (pb.si, pb.frame) == (1, 29)  # question 2's model frame
        assert shown_frame(a, data_dir.means) == 29
        assert a.time_lbl.cget("text").startswith("sampled frame 2/3")
        assert a.hint_lbl.cget("text") == "in the question's time reference"
        assert len(canvas_items(a.timeline, "line", "#0969da")) == 3  # a tick each
        a.browse(2)  # question 1: no model frame in its time reference
        assert pb.frame == 59
        assert a.hint_lbl.cget("text") == (
            "no model frame falls in the question's time reference"
        )
        a.play_pause()  # at the end: from the first sampled frame
        a._last -= 1.0  # 1 s at 2 sampled frames per second
        a._tick()
        assert pb.si == 2

        a._on_key(a.keys["<KeyPress-f>"])  # off: the whole video again
        assert not pb.frame_mode and not a.frame_var.get() and not a.frame_mode
        a.set_frame_mode(True)
        a.next_video(1)  # kept for the next video (no file: just the flag)
        assert a.key == "vidTvShow01" and a.frame_mode and a.frame_var.get()
        a.toggle_frame_mode()
        a.next_video(-1)
        assert a.pb is not None and not a.pb.frame_mode
    finally:
        a.close_video()


def test_app_next_video_walks_the_list(app):
    app.open_video("vidCartoon1")
    seen = [app.key]
    for _ in range(3):
        app.next_video(1)
        seen.append(app.key)
    assert seen == KEYS + ["vidTvShow01"]
    app.close_video()
    assert app.picker_tree.selection() == ("vidTvShow01",)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_parse_args_defaults():
    args = il.parse_args([])
    assert (args.root, args.videos) == (il.DEFAULT_ROOT, il.DEFAULT_VIDEOS)
    assert (args.gen, args.video, args.uid, args.category) == (None,) * 4
    assert (args.qtype, args.window, args.result) == (None,) * 3
    assert (args.frame_mode, args.frames) == (False, 32)
    args = il.parse_args(["--frame-mode", "--frames", "64"])
    assert (args.frame_mode, args.frames) == (True, 64)


def test_parse_args_question_types():
    for name in ("TG", "tg", "temporal grounding", "temporal_grounding", "Temporal Grounding"):  # fmt: skip
        assert il.parse_args(["--type", name]).qtype == "temporal grounding"
    assert il.parse_args(["--type", "Rea"]).qtype == "reasoning"
    with pytest.raises(argparse.ArgumentTypeError, match="ER \\(entity recognition\\)"):
        il.qtype_arg("nope")
    for bad in (["--type", "nope"], ["--category", "news"], ["--frames", "0"]):
        with pytest.raises(SystemExit):
            il.parse_args(bad)


def cli(data_dir, *extra: str) -> list[str]:
    return ["--root", str(data_dir.root), "--videos", str(data_dir.videos), *extra]


def test_load(data_dir):
    args = il.parse_args(
        cli(data_dir, "--video", "vidS", "--type", "rea", "--category", "sport")
        + ["--window", "seen", "--frames", "3"]
    )
    ds, flt, key, uid = il.load(args)
    assert (key, uid, ds.n_sampled) == ("vidSport001", None, 3)
    assert flt == Filter("sport", "reasoning", "seen")


def test_load_uid(data_dir):
    _, _, key, uid = il.load(il.parse_args(cli(data_dir, "--uid", " 1 ")))
    assert (key, uid) == ("vidSport001", "1")
    with pytest.raises(ValueError, match="about video vidSport001, not vidTvShow01"):
        il.load(il.parse_args(cli(data_dir, "--uid", "1", "--video", "vidT")))
    with pytest.raises(ValueError, match="No question with uid 999"):
        il.load(il.parse_args(cli(data_dir, "--uid", "999")))
    args = cli(data_dir, "--uid", "1", "--window", "seen", "--frames", "3")
    with pytest.raises(ValueError, match="does not pass the filter"):
        il.load(il.parse_args(args))


def test_main_exits_on_bad_input(data_dir, tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        il.main(["--root", str(tmp_path)])
    with pytest.raises(SystemExit, match="No video matching"):
        il.main(cli(data_dir, "--video", "nope"))


# --------------------------------------------------------------------------- #
# Generations
# --------------------------------------------------------------------------- #
LVBENCH_ANSWERS = {"2": "B", "1": "C", "3": "D", "10": "b", "999": "A"}


def sample(uid: str, raw: str, target: str, score: bool | None) -> dict:
    """A record of an lmms-eval lvbench samples log."""
    r = {
        "doc_id": int(uid),
        "doc": {"uid": uid, "answer": target, "time_reference": "00:00-00:01"},
        "target": target,
        "arguments": [f"prompt {uid}", {"max_new_tokens": 16}],
        "resps": [[raw]],
        "filtered_resps": [raw],
    }
    return r if score is None else r | {"lvbench_score": score}


SAMPLES = [
    sample("2", "The answer is (B).", "B", True),
    sample("1", "Based on the video, C", "A", False),
    sample("3", "D", "D", True),
    sample("20", "(A) The host leaves", "C", True),  # scored right, reads as A
    sample("21", "B", "A", None),  # unscored; the file's answer differs
    sample("999", "A", "A", True),
]


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> SimpleNamespace:
    """LVBench's answer file, and a run folder in each lmms-eval log format."""
    base = tmp_path_factory.mktemp("runs")
    answers = base / "answers.json"
    answers.write_text(json.dumps(LVBENCH_ANSWERS))
    new = base / "run-new" / "lvbench" / "org__Model"
    new.mkdir(parents=True)
    log = new / "20261206_120000_samples_lvbench.jsonl"
    log.write_text("\n".join(json.dumps(s) for s in SAMPLES))
    results = {"model_name": "org/Model", "config": {"model_args": "x=1"}}
    (new / "20261206_120000_results.json").write_text(json.dumps(results))
    old = base / "run-old" / "lvbench"
    old.mkdir(parents=True)
    args = {
        "model": "qwen2_5_vl",
        "model_args": "pretrained=/pvc/models/Local-8B,max_frames_num=32",
    }
    (old / "lvbench.json").write_text(json.dumps({"args": args, "logs": SAMPLES}))
    return SimpleNamespace(
        answers=answers,
        new=log,
        old=old / "lvbench.json",
        new_run=base / "run-new",
        old_run=base / "run-old",
        base=base,
    )


@pytest.fixture
def lds(data_dir, runs) -> Dataset:
    """A dataset with LVBench's answer file attached."""
    d = Dataset(data_dir.root, data_dir.videos, K)
    d.attach(il.Generations(runs.answers))
    return d


@pytest.fixture
def gds(data_dir, runs) -> Dataset:
    """A dataset with the lmms-eval answers attached."""
    d = Dataset(data_dir.root, data_dir.videos, K)
    d.attach(il.Generations(runs.new))
    return d


def preds(ds: Dataset) -> dict[str, tuple[str, float, str] | None]:
    return {
        q.uid: (q.pred.parsed, q.pred.score, q.pred.scored_by) if q.pred else None
        for q in ds.questions
    }


def test_parse_answer():
    cases = {
        "B": "B",
        "(C) text": "C",
        "D.": "D",
        "[A]": "A",
        " B) Snowy": "B",
        "Based on the video, C": "C",  # not the B of "Based"
        "The answer is (A) Grey.": "A",
        "I think the answer is B": "B",
        "Answer: D": "D",
        "option C is right": "C",
        "I choose C.": "C",
        "answer: b": "",
        "Bananas": "",
        "": "",
    }
    for raw, want in cases.items():
        assert il.parse_answer(raw) == want, raw
    assert il.parse_answer("C", "AB") == ""  # not an option of this question
    assert il.parse_answer("(E)", "ABCDE") == "E"


def test_lvbench_answer_file(lds, runs):
    gen = lds.gen
    assert gen is not None and gen.path == runs.answers and gen.model == "answers"
    assert gen.unmatched == ["999"]
    assert preds(lds) == {
        "2": ("B", 1.0, "LVBench"),
        "1": ("C", 0.0, "LVBench"),
        "3": ("D", 1.0, "LVBench"),
        "4": None,
        "20": None,
        "21": None,
        "10": ("", 0.0, "LVBench"),  # exact match: "b" is not "A"
    }


def test_lvbench_answer_file_scores_by_exact_match(ds, tmp_path):
    p = tmp_path / "answers.json"
    p.write_text(json.dumps({"2": "B.", "3": {"prediction": "D."}}))
    ds.attach(il.Generations(p))
    assert preds(ds)["2"] == ("B", 0.0, "LVBench")  # as compute_accuracy has it
    assert preds(ds)["3"] == ("D", 1.0, "parsed")  # a record: its letter is read
    lines = il.question_lines(ds.by_uid["2"])
    assert lines[-1] == (
        "note: LVBench's exact match scored it wrong, but the letter read here is B\n",
        "warn",
    )


def test_lmms_eval_samples_log(gds, runs):
    gen = gds.gen
    assert gen is not None and gen.model == "org/Model" and gen.unmatched == ["999"]
    a = gen.answers["2"]
    assert (a.raw, a.score, a.ground_truth, a.prompt, a.exact) == (
        "The answer is (B).",
        1.0,
        "B",
        "prompt 2",
        False,
    )
    assert preds(gds) == {
        "2": ("B", 1.0, "lmms-eval"),
        "1": ("C", 0.0, "lmms-eval"),
        "3": ("D", 1.0, "lmms-eval"),
        "4": None,
        "20": ("A", 1.0, "lmms-eval"),  # its own score wins
        "21": ("B", 1.0, "parsed"),
        "10": None,
    }


def test_lmms_eval_old_log_format(runs, tmp_path):
    gen = il.Generations(runs.old)
    assert gen.model == "Local-8B" and sorted(gen.answers) == sorted(
        s["doc"]["uid"] for s in SAMPLES
    )
    d = json.loads(runs.old.read_text())
    d["args"]["log_samples_suffix"] = "my_model_32f"
    p = tmp_path / "lvbench.json"
    p.write_text(json.dumps(d))
    assert il.Generations(p).model == "my_model_32f"
    d["args"] = {"model": "qwen2_5_vl", "model_args": "pretrained=org/Qwen-7B"}
    p.write_text(json.dumps(d))
    assert il.Generations(p).model == "org/Qwen-7B"
    d["args"] = {}
    p.write_text(json.dumps(d))
    assert il.Generations(p).model == tmp_path.name


def test_generations_plain_records(ds, tmp_path):
    records = [{"uid": 2, "prediction": "B"}, {"uid": "1", "response": "(D)"}, {}]
    p = tmp_path / "sub" / "preds.jsonl"
    p.parent.mkdir()
    p.write_text("\n".join(json.dumps(r) for r in records))
    gen = il.Generations(p)
    assert gen.model == "sub"  # no results.json beside it
    ds.attach(gen)
    assert preds(ds)["2"] == ("B", 1.0, "parsed")
    assert preds(ds)["1"] == ("D", 0.0, "parsed")
    p = tmp_path / "preds.json"
    p.write_text(json.dumps(records))
    assert sorted(il.Generations(p).answers) == ["1", "2"]
    p.write_text("3")
    with pytest.raises(ValueError, match="holds no answers"):
        il.Generations(p)


def test_find_generation_file(runs, tmp_path):
    assert il.find_generation_file(runs.old_run) == runs.old
    assert il.find_generation_file(runs.new_run) == runs.new
    assert il.find_generation_file(runs.answers) == runs.answers
    with pytest.raises(ValueError, match="Several"):
        il.find_generation_file(runs.base)
    with pytest.raises(FileNotFoundError, match="No lvbench.json"):
        il.find_generation_file(tmp_path)
    with pytest.raises(FileNotFoundError):
        il.find_generation_file(tmp_path / "nope.json")


def test_scores(gds):
    qs = gds.questions
    assert il.mean_score(qs) == pytest.approx(0.8)
    assert il.type_scores(qs) == {  # 20 counts for TG and EU
        "event understanding": 1.0,
        "entity recognition": 0.0,
        "temporal grounding": 0.5,
        "reasoning": 1.0,
        "summarization": 1.0,
    }
    assert il.mean_score([]) is None and il.type_scores([]) == {}


def test_filter_by_result(gds):
    def kept(result: str) -> list[str]:
        qs = [q for q in gds.questions if Filter(result=result).keep(q)]
        return sorted(uids(qs), key=il._uid_key)

    assert kept("right") == ["2", "3", "20", "21"]
    assert kept("wrong") == ["1"]
    assert kept("missing") == ["4", "10"]


def test_video_rows_score(gds):
    rows = {r.key: r for r in il.video_rows(gds, Filter())}
    assert rows["vidSport001"].score == pytest.approx(2 / 3)
    assert rows["vidTvShow01"].score == 1.0 and rows["vidCartoon1"].score is None
    wrong = il.video_rows(gds, Filter(result="wrong"))
    assert [(r.key, r.n_questions) for r in wrong] == [("vidSport001", 1)]


def test_model_cell(gds):
    cells = {q.uid: il.model_cell(q) for q in gds.questions}
    assert cells == {
        "2": ("B ✓", "ok"),
        "1": ("C ✗", "bad"),
        "3": ("D ✓", "ok"),
        "4": ("-", "none"),
        "20": ("A ✓", "ok"),
        "21": ("B ✓", "ok"),
        "10": ("-", "none"),
    }


def test_question_lines_model_wrong_choice(lds):
    lines = il.question_lines(lds.by_uid["1"], with_model=True)  # A, model C
    assert lines[1:] == [
        ("✓\t(A) Grey   ← correct\n", "correct"),
        ("\t(B) Red\n", "option"),
        ("✗\t(C) Blue   ← model\n", "wrong"),
        ("\t(D) Green\n", "option"),
        ("\n", ""),
        ("Model answered C: wrong (correct: A)\n", "model_bad"),
    ]


def test_question_lines_model_right_choice(gds):
    lines = il.question_lines(gds.by_uid["2"])
    assert ("✓\t(B) y   ← correct + model\n", "correct") in lines
    assert lines[-2:] == [
        ("Model answered B: correct\n", "model_ok"),
        ("raw output: The answer is (B).\n", "raw"),
    ]


def test_question_lines_model_notes(gds, lds):
    lines = il.question_lines(gds.by_uid["20"])  # C; lmms-eval: right; reads A
    assert ("✗\t(A) a   ← model\n", "wrong") in lines
    assert lines[-1] == (
        "note: lmms-eval scored it right, but the letter read here is A\n",
        "warn",
    )
    lines = il.question_lines(gds.by_uid["21"])
    assert lines[-1] == (
        "note: the answer is A in the generation file but B in the dataset\n",
        "warn",
    )
    lines = il.question_lines(lds.by_uid["10"])  # "b"
    assert lines[-2:] == [
        ("Model gave no option letter: wrong\n", "model_bad"),
        ("raw output: b\n", "raw"),
    ]


def test_question_lines_cuts_long_raw_output(ds):
    q = ds.by_uid["2"]
    q.pred = il.Prediction("B " + "y" * 500, "B", 1.0, "parsed")
    raw = next(t for t, tag in il.question_lines(q, max_raw=50) if tag == "raw")
    assert raw.endswith("...\n") and len(raw) == len("raw output: ") + 50 + 1
    q.pred = il.Prediction("  ", "", 0.0, "parsed")  # an empty output
    lines = il.question_lines(q)
    assert lines[-1] == ("Model gave no option letter: wrong\n", "model_bad")


def test_app_with_generations(tk_root, gds):
    a = il.App(tk_root, gds)
    try:
        assert tk_root.title() == "LVBench | org/Model"
        texts = label_texts(a.picker)
        want = (
            "model org/Model   |   answers to 5/7 questions (1 more match no "
            "question)   |   accuracy 80.0   (ER 0.0, EU 100.0, TG 50.0, Rea 100.0, "
            "Sum 100.0)"
        )
        assert want in texts, texts
        assert a.count_lbl.cget("text") == "3 videos, 7 questions, accuracy 80.0"
        assert [row_values(a, k)[-1] for k in KEYS] == ["-", "67", "100"]
        assert "temporal grounding (2)  50.0" in a._choices["type"]

        a._vars["model"].set("missing")
        a._on_filter()
        assert a.flt == Filter(result="missing")
        assert a.picker_tree.get_children() == ("vidCartoon1", "vidSport001")
        a.set_filter(Filter(result="wrong"))
        assert a._vars["model"].get() == "wrong"
        assert a.count_lbl.cget("text") == "1 videos, 1 questions, accuracy 0.0"

        a.set_filter(Filter())
        a.open_video("vidSport001")
        assert tk_root.title() == "LVBench | org/Model | vidSport001"
        assert "model 67%" in " ".join(label_texts(a.player))
        rows = [a.qtree.item(i) for i in a.qtree.get_children()]
        assert [r["values"][4] for r in rows] == ["B ✓", "D ✓", "C ✗", "-"]
        assert [r["tags"] for r in rows] == [["ok"], ["ok"], ["bad"], ["none"]]
        assert "Model answered B: correct" in panel_text(a)
        a.browse(2)
        assert "Model answered C: wrong (correct: A)" in panel_text(a)
        assert "Time reference" in panel_text(a)  # still follows
        a.browse(1)
        assert "Model: no answer for this question" in panel_text(a)
    finally:
        a.close_video()


def test_app_without_generations_has_no_model_parts(tk_root, ds):
    a = il.App(tk_root, ds)
    try:
        assert "model" not in a._vars and tk_root.title() == "LVBench"
        a.open_video("vidSport001")
        assert len(a.qtree["columns"]) == 5
        assert "Model" not in panel_text(a)
    finally:
        a.close_video()


def test_load_with_generations(data_dir, runs):
    args = il.parse_args([str(runs.new_run), *cli(data_dir, "--result", "wrong")])
    ds, flt, _, _ = il.load(args)
    assert ds.gen is not None and ds.gen.path == runs.new
    assert flt == Filter(result="wrong")


def test_load_generation_errors(data_dir, runs, tmp_path):
    with pytest.raises(ValueError, match="needs a generation file"):
        il.load(il.parse_args(cli(data_dir, "--result", "wrong")))
    p = tmp_path / "answers.json"
    p.write_text(json.dumps({"5000": "A"}))
    with pytest.raises(ValueError, match="None of the answers"):
        il.load(il.parse_args([str(p), *cli(data_dir)]))
    with pytest.raises(SystemExit, match="not found"):
        il.main([str(tmp_path / "nope.json"), *cli(data_dir)])
    with pytest.raises(SystemExit, match="Several"):
        il.main([str(runs.base), *cli(data_dir)])
