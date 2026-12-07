"""Tests for vsi-bench/inspect_vsibench.py.  Run with `pytest` from the repo root."""

from __future__ import annotations

import itertools
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vsi-bench"))

import inspect_vsibench as iv
from inspect_vsibench import Dataset, Filter, Playback, Question, SceneMeta

FPS = 10
N_FRAMES = 60  # the synthetic video is 6 s long
LEVEL = 4  # frame i is filled with grey level i * LEVEL


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def row(qid, source, scene, qtype, question, gt, options=None) -> dict:
    return {
        "id": qid,
        "dataset": source,
        "scene_name": scene,
        "question_type": qtype,
        "question": question,
        "ground_truth": gt,
        "options": options,
    }


ROWS = [  # as in test.jsonl: grouped by type, not by scene
    row(0, "arkitscenes", "41069025", "object_counting", "How many table(s) are in this room?", "4"),
    row(1, "arkitscenes", "41069025", "object_rel_direction_easy", "Is the tv to the left or the right of the sofa?", "B", ["A. left", "B. right"]),
    row(2, "arkitscenes", "41069025", "room_size_estimation", "What is the size of this room (in square meters)?\nIf multiple rooms are shown, estimate the size of the combined space.", "26.4"),
    row(3, "scannet", "scene0251_00", "object_abs_distance", "What is the distance between the chair and the door (in meters)?", "2.9"),
    row(4, "scannet", "scene0251_00", "route_planning", "Which turns take you from the bed to the toilet?", "C", ["A. Turn Back, Turn Left", "B. Turn Left, Turn Left", "C. Turn Left, Turn Right"]),
    row(6, "scannetpp", "45b0dac5e3", "obj_appearance_order", "What will be the first-time appearance order of: cup, door?", "A", ["A. cup, door", "B. door, cup"]),
    row(9, "arkitscenes", "41069043", "object_counting", "How many chair(s) are in this room?", "2"),
]  # fmt: skip
PRUNED = [1, 3, 6]
SCENES = ["41069025", "41069043", "scene0251_00", "45b0dac5e3"]  # by source, name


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
    """Dataset root + meta info.

    41069025 (arkitscenes): 3 questions, a video and meta info. 41069043: no
    video. scene0251_00 (scannet): no video. 45b0dac5e3 (scannetpp): a video
    file that doesn't decode. Questions 1, 3 and 6 are pruned.
    """
    base = tmp_path_factory.mktemp("vsi")
    root = base / "VSI-Bench"
    root.mkdir()
    lines = "".join(json.dumps(r) + "\n" for r in ROWS)
    (root / "test.jsonl").write_text(lines, encoding="utf-8")
    (root / "pruned_ids.txt").write_text("\n".join(map(str, PRUNED)))
    (root / "arkitscenes").mkdir()
    (root / "scannetpp").mkdir()
    means = write_video(root / "arkitscenes" / "41069025.mp4")
    (root / "scannetpp" / "45b0dac5e3.mp4").write_bytes(b"not a video")
    meta = base / "meta_info"
    meta.mkdir()
    scene_meta = {
        "dataset": "arkitscenes",
        "room_size": 26.37,
        "object_counts": {"table": 4, "chair": 2, "tv": 1},
        "object_bbox": {},
    }
    (meta / "arkitscenes_meta_info_val.json").write_text(
        json.dumps({"41069025": scene_meta})
    )
    return SimpleNamespace(root=root, meta=meta, means=means)


@pytest.fixture
def ds(data_dir) -> Dataset:
    return Dataset(data_dir.root, data_dir.meta)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def test_dataset_groups_questions_by_scene_in_type_order(ds):
    assert len(ds.questions) == len(ROWS)
    assert ds.scenes() == SCENES
    assert [q.id for q in ds.scene_questions("41069025")] == [0, 2, 1]
    assert ds.source_of["scene0251_00"] == "scannet"
    assert ds.scene_questions("nope") == []


def test_question_fields(ds):
    na, mca = ds.scene_questions("scene0251_00")
    assert (mca.id, mca.source, mca.qtype, mca.ground_truth) == (
        4,
        "scannet",
        "route_planning",
        "C",
    )
    assert mca.is_mca and mca.pruned is False and mca.subset == "debiased"
    assert mca.option_items()[2] == ("C", "Turn Left, Turn Right")
    assert not na.is_mca and na.options == [] and na.subset == "pruned"


def test_answer_text_units(ds):
    qs = ds.scene_questions("41069025")
    assert [q.answer_text() for q in qs] == ["4", "26.4 m²", "B"]
    assert ds.scene_questions("scene0251_00")[0].answer_text() == "2.9 m"
    q = Question(1, "s", "x", "object_size_estimation", "?", [], "62")
    assert q.answer_text() == "62 cm"


def test_option_items_and_unknown_types():
    q = Question(
        0, "s", "x", "new_type", "?", ["left", "B) right", " C .  ahead "], "B"
    )
    assert q.option_items() == [("", "left"), ("B", "right"), ("C", "ahead")]
    assert q.is_mca  # unknown type: multiple choice if it has options
    assert not Question(0, "s", "x", "new_type", "?", [], "3").is_mca


def test_pruned_column_wins_over_pruned_ids():
    d = row(1, "scannet", "x", "object_counting", "?", "3") | {"pruned": False}
    assert Question.from_json(d, {1}).pruned is False
    del d["pruned"]
    assert Question.from_json(d, {1}).pruned is True
    assert Question.from_json(d, None).pruned is None
    assert Question.from_json(d, None).subset == ""


def test_filter(ds):
    def ids(flt: Filter) -> list[int]:
        return sorted(q.id for q in ds.questions if flt.keep(q))

    assert ids(Filter()) == [0, 1, 2, 3, 4, 6, 9]
    assert ids(Filter(subset="debiased")) == [0, 2, 4, 9]
    assert ids(Filter(subset="pruned")) == [1, 3, 6]
    assert ids(Filter(source="arkitscenes")) == [0, 1, 2, 9]
    assert ids(Filter(qtype="object_counting", subset="debiased")) == [0, 9]
    assert Filter().describe() == ""
    assert (
        Filter("scannet", "route_planning", "pruned").describe()
        == "scannet, route_planning, pruned"
    )


def test_dataset_without_pruned_ids_or_meta(data_dir, tmp_path):
    shutil.copy(data_dir.root / "test.jsonl", tmp_path / "test.jsonl")
    d = Dataset(tmp_path)
    assert not d.has_pruned and d.meta == {}
    assert {q.pruned for q in d.questions} == {None}
    assert not any(Filter(subset="debiased").keep(q) for q in d.questions)
    assert iv.scene_rows(d, Filter())[0].n_debiased is None


def test_dataset_missing_questions(tmp_path):
    with pytest.raises(FileNotFoundError, match="test.jsonl"):
        Dataset(tmp_path)


def test_load_meta(data_dir, tmp_path):
    assert iv.load_meta(data_dir.meta) == {
        "41069025": SceneMeta(26.37, {"table": 4, "chair": 2, "tv": 1})
    }
    assert iv.load_meta(tmp_path / "nope") == {}
    assert iv.load_meta(None) == {}


def test_video_path(ds, data_dir):
    assert ds.video_path("41069025") == data_dir.root / "arkitscenes" / "41069025.mp4"


def test_resolve(ds):
    assert ds.resolve("scene0251_00") == "scene0251_00"
    assert ds.resolve("scene02") == "scene0251_00"
    assert ds.resolve("41069025.mp4") == "41069025"
    assert ds.resolve("45b") == "45b0dac5e3"
    with pytest.raises(ValueError, match="ambiguous"):
        ds.resolve("41069")
    with pytest.raises(ValueError, match="No scene"):
        ds.resolve("nope")


def test_scene_rows(ds):
    rows = {r.scene: r for r in iv.scene_rows(ds, Filter())}
    assert list(rows) == SCENES
    r = rows["41069025"]
    assert (r.source, r.n_questions, r.n_mca, r.n_na, r.n_debiased) == (
        "arkitscenes",
        3,
        1,
        2,
        2,
    )
    assert r.room_size == pytest.approx(26.37) and r.has_video
    assert rows["41069043"].room_size is None and not rows["41069043"].has_video
    assert rows["45b0dac5e3"].has_video  # the file exists, even if it doesn't decode

    counting = iv.scene_rows(ds, Filter(qtype="object_counting"))
    assert [(r.scene, r.n_questions) for r in counting] == [
        ("41069025", 1),
        ("41069043", 1),
    ]
    pruned = iv.scene_rows(ds, Filter(subset="pruned"))
    assert [r.scene for r in pruned] == ["41069025", "scene0251_00", "45b0dac5e3"]


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
def test_question_lines_multiple_choice(ds):
    q = ds.scene_questions("scene0251_00")[1]  # route planning, gt C
    assert iv.question_lines(q) == [
        ("Which turns take you from the bed to the toilet?\n", "question"),
        ("\tA. Turn Back, Turn Left\n", "option"),
        ("\tB. Turn Left, Turn Left\n", "option"),
        ("✓\tC. Turn Left, Turn Right   ← correct\n", "correct"),
    ]


def test_question_lines_numerical(ds):
    q = ds.scene_questions("41069025")[1]  # room size, a two-line question
    assert iv.question_lines(q) == [
        (q.question + "\n", "question"),
        ("Answer: 26.4 m²\n", "answer"),
    ]
    assert "?\nIf multiple" in q.question


def test_question_lines_warns_when_ground_truth_is_no_option():
    q = Question(0, "s", "x", "object_rel_distance", "?", ["A. a", "B. b"], "E")
    lines = iv.question_lines(q)
    assert [tag for _, tag in lines] == ["question", "option", "option", "warn"]


def test_scene_lines():
    assert iv.scene_lines(None) == []
    assert iv.scene_lines(SceneMeta(26.37, {"tv": 1, "chair": 2, "table": 2})) == [
        ("Scene\n", "section"),
        ("room size 26.4 m²\n", "scene"),
        ("objects: chair ×2, table ×2, tv ×1\n", "scene"),
    ]
    assert iv.scene_lines(SceneMeta(None)) == [("Scene\n", "section")]


def test_meta_text(ds):
    qs = ds.scene_questions("41069025")
    assert iv.meta_text(qs[0]) == (
        "id 0  |  object_counting (numerical)  |  in VSI-Bench-Debiased"
    )
    assert iv.meta_text(qs[2]) == (
        "id 1  |  object_rel_direction_easy (multiple choice)"
        "  |  pruned from VSI-Bench-Debiased"
    )
    q = Question(5, "s", "x", "route_planning", "?", ["A. a"], "A")
    assert iv.meta_text(q) == "id 5  |  route_planning (multiple choice)"


def test_fmt_ts():
    assert iv.fmt_ts(0) == "00:00.0"
    assert iv.fmt_ts(-3) == "00:00.0"
    assert iv.fmt_ts(75.26) == "01:15.3"
    assert iv.fmt_ts(59.96) == "01:00.0"
    assert iv.fmt_ts(3725.5) == "1:02:05.5"


# --------------------------------------------------------------------------- #
# Playback
# --------------------------------------------------------------------------- #
@pytest.fixture
def pb() -> Playback:
    return Playback(FPS, N_FRAMES)


def test_playback_starts_paused(pb):
    assert pb.paused and pb.frame == 0 and pb.speed == 1.0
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
    pb.play_pause()
    assert pb.paused and pb.frame == 0


def test_skip_and_seek_clamp(pb):
    pb.skip(2.0)
    assert pb.frame == 20
    pb.skip(-100)
    assert pb.frame == 0
    pb.skip(100)
    assert pb.frame == N_FRAMES - 1
    pb.seek(-5)
    assert pb.frame == 0


def test_step_pauses(pb):
    pb.play_pause()
    pb.step(1)
    assert pb.paused and pb.frame == 1
    pb.step(-3)
    assert pb.frame == 0


def test_speed_limits(pb):
    pb.faster()
    assert pb.speed == 1.5
    for _ in range(10):
        pb.slower()
    assert pb.speed == iv.SPEEDS[0]
    for _ in range(10):
        pb.faster()
    assert pb.speed == iv.SPEEDS[-1]


def test_end_at_shortens_the_video(pb):
    pb.play_pause()
    pb.advance(52)
    pb.end_at(49)  # the decoder has no frames past 49
    assert pb.n_frames == 50 and pb.frame == 49 and pb.paused


def test_bad_fps_and_frame_count_fall_back():
    assert Playback(0.0, 10).fps == 30.0
    assert Playback(float("nan"), 10).fps == 30.0
    assert Playback(10, 0).n_frames == 1


# --------------------------------------------------------------------------- #
# Video decoding
# --------------------------------------------------------------------------- #
def test_video_reader_random_access(data_dir):
    r = iv.VideoReader(data_dir.root / "arkitscenes" / "41069025.mp4")
    try:
        assert r.fps == pytest.approx(FPS)
        assert r.n_frames == N_FRAMES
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
        iv.VideoReader(tmp_path / "nope.mp4")
    with pytest.raises(RuntimeError):
        iv.VideoReader(data_dir.root / "scannetpp" / "45b0dac5e3.mp4")


def test_frame_to_photo_keeps_aspect(tk_root):
    np = pytest.importorskip("numpy")
    img = iv.frame_to_photo(np.zeros((100, 200, 3), np.uint8), 400, 400, tk_root)
    assert (img.width(), img.height()) == (400, 200)


# --------------------------------------------------------------------------- #
# GUI
# --------------------------------------------------------------------------- #
def panel_text(app: iv.App) -> str:
    return app.text.get("1.0", "end")


def shown_frame(app: iv.App, means: list[float]) -> int:
    assert app.reader is not None
    return frame_index(app.reader.frame, means)


def row_values(app: iv.App, scene: str) -> list[str]:
    return [str(v) for v in app.picker_tree.item(scene, "values")]


@pytest.fixture
def app(tk_root, ds):
    a = iv.App(tk_root, ds)
    yield a
    a.close_scene()  # stop the playback timer


def test_app_lists_scenes(app):
    tree = app.picker_tree
    assert tree.get_children() == tuple(SCENES)
    assert row_values(app, "41069025") == [
        "arkitscenes", "3", "1", "2", "2", "26.4", "ok",
    ]  # fmt: skip
    assert row_values(app, "41069043")[-2:] == ["-", "missing"]
    assert "missing" in tree.item("41069043", "tags")
    assert tree.selection() == ("41069025",)
    assert app.count_lbl.cget("text") == "4 scenes, 7 questions"


def test_app_filter_bar(app):
    assert app._vars["type"].get() == "all"
    assert "object_counting (2)" in app._choices["type"]
    assert "route_planning (1)" in app._choices["type"]
    app._vars["type"].set("object_counting (2)")
    app._on_filter()
    assert app.flt == Filter(qtype="object_counting")
    assert app.picker_tree.get_children() == ("41069025", "41069043")
    app._vars["type"].set("all")
    app._vars["subset"].set("pruned")
    app._on_filter()
    assert app.picker_tree.get_children() == ("41069025", "scene0251_00", "45b0dac5e3")
    assert app.count_lbl.cget("text") == "3 scenes, 3 questions"


def test_app_initial_filter_shows_in_the_bar(tk_root, ds):
    a = iv.App(tk_root, ds, Filter("scannet", None, "debiased"))
    assert [a._vars[n].get() for n in ("source", "type", "subset")] == [
        "scannet",
        "all",
        "debiased",
    ]
    assert a.picker_tree.get_children() == ("scene0251_00",)


def test_app_keeps_the_selected_scene_across_filters(app):
    app._select_row("41069043")
    app.set_filter(Filter(qtype="object_counting"))
    assert app.picker_tree.selection() == ("41069043",)
    app.set_filter(Filter(source="scannet"))
    assert app.picker_tree.selection() == ("scene0251_00",)


def test_app_plays_a_scene(tk_root, app, data_dir):
    app.open_scene("41069025")
    tk_root.update()
    pb = app.pb
    assert pb is not None and pb.n_frames == N_FRAMES
    assert shown_frame(app, data_dir.means) == 0
    text = panel_text(app)
    assert text.startswith("How many table(s)")
    assert "Answer: 4\n" in text and "room size 26.4 m²" in text
    assert app.q_header.cget("text") == "Question 1/3"
    assert app.qtree.selection() == ("0",)
    types = [app.qtree.item(i, "values")[0] for i in app.qtree.get_children()]
    assert types == ["Obj. Count", "Room Size", "Rel. Dir. easy"]

    app.play_pause()
    assert "Pause" in app.play_btn.cget("text")
    app.advance(15)
    assert pb.frame == 15 and shown_frame(app, data_dir.means) == 15
    app.advance(100)
    assert pb.paused and shown_frame(app, data_dir.means) == N_FRAMES - 1
    assert "Play" in app.play_btn.cget("text")


def test_app_controls(tk_root, app, data_dir):
    app.open_scene("41069025")
    pb = app.pb
    assert pb is not None
    app.skip(2.0)
    assert pb.frame == 20 and shown_frame(app, data_dir.means) == 20
    app.step_frames(1)
    assert pb.frame == 21 and shown_frame(app, data_dir.means) == 21
    app.step_frames(-2)
    assert pb.frame == 19
    assert app.time_lbl.cget("text") == "00:01.9 / 00:06.0   frame 19"
    app.faster()
    assert app.speed_lbl.cget("text") == "1.5x"
    app.slower()
    app.slower()
    assert app.speed_lbl.cget("text") == "0.5x"
    app.restart()
    assert pb.frame == 0 and shown_frame(app, data_dir.means) == 0


def test_app_timer_plays_in_real_time(tk_root, app):
    app.open_scene("41069025")
    pb = app.pb
    assert pb is not None
    app.play_pause()
    app._last -= 0.3  # 0.3 s passed since Play: 3 frames at 10 fps
    app._tick()
    assert 3 <= pb.frame <= 4 and not pb.paused


def test_app_browse_and_question_row_click(tk_root, app):
    app.open_scene("41069025")
    app.browse(1)
    assert app.q_index == 1 and panel_text(app).startswith("What is the size")
    app.qtree.selection_set("2")  # as if the row was clicked
    tk_root.update()
    assert app.q_index == 2 and panel_text(app).startswith("Is the tv")
    assert "✓\tB. right   ← correct" in panel_text(app)
    assert "pruned from VSI-Bench-Debiased" in app.q_meta.cget("text")
    app.browse(5)
    assert app.q_index == 2
    app.browse(-5)
    assert app.q_index == 0
    assert app.pb is not None and app.pb.frame == 0


def test_app_scene_without_video(tk_root, app):
    app.open_scene("scene0251_00")
    tk_root.update()
    assert app.pb is None and app.reader is None
    assert "No video for this scene" in app.video.itemcget(app._msg, "text")
    assert app.play_btn.instate(["disabled"])
    assert panel_text(app).startswith("What is the distance")
    for action in (app.play_pause, app.restart, app.faster):
        action()  # no-ops without a video
    app.skip(5)
    app.step_frames(1)
    app.browse(1)
    assert panel_text(app).startswith("Which turns")
    assert "Scene" not in panel_text(app)  # no meta info for this scene


def test_app_unreadable_video(tk_root, app):
    app.open_scene("45b0dac5e3")
    assert app.pb is None
    assert app.video.itemcget(app._msg, "text").startswith("Could not open video")
    assert panel_text(app).startswith("What will be the first-time")


def test_app_filtered_scene(tk_root, ds):
    a = iv.App(tk_root, ds, Filter(subset="debiased"))
    a.open_scene("41069025")
    assert [q.id for q in a.questions] == [0, 2]
    assert a.qtree.get_children() == ("0", "1")
    a.set_filter(Filter(subset="pruned"))
    a.open_scene("41069043")  # opened directly: no question passes the filter
    assert a.q_index is None
    assert a.q_header.cget("text") == "No questions for this scene (pruned)"
    assert panel_text(a).strip() == ""
    a.browse(1)
    a.close_scene()


def test_app_keyboard(tk_root, app):
    # Synthetic key events don't reach a withdrawn window, so run the bound
    # actions the way the bindings do.
    for seq in app.keys:
        assert tk_root.bind(seq), seq

    def press(seq: str) -> None:
        app._on_key(app.keys[seq])

    press("<space>")  # in the scene list: ignored
    assert app.scene is None
    app.open_scene("41069025")
    pb = app.pb
    assert pb is not None
    press("<Right>")  # +5 s
    assert pb.frame == 50
    press("<Right>")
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
    press("<KeyPress-n>")
    press("<Down>")
    assert app.q_index == 2
    press("<Up>")
    press("<KeyPress-p>")
    assert app.q_index == 0
    press("<bracketright>")
    assert pb.speed == 1.5
    press("<bracketleft>")
    assert pb.speed == 1.0
    press("<space>")
    assert not pb.paused
    press("<Next>")
    assert app.scene == "41069043" and app.pb is None
    press("<Prior>")
    press("<Prior>")  # already the first scene
    assert app.scene == "41069025"
    press("<Escape>")
    assert app.scene is None
    assert app.picker_tree.selection() == ("41069025",)


def test_app_next_scene_walks_the_list(tk_root, app):
    app.open_scene("41069025")
    seen = [app.scene]
    for _ in range(4):
        app.next_scene(1)
        seen.append(app.scene)
    assert seen == SCENES + ["45b0dac5e3"]
    app.close_scene()
    assert app.picker_tree.selection() == ("45b0dac5e3",)


def test_app_timeline_click_seeks(tk_root, app):
    app.open_scene("41069025")
    pb = app.pb
    assert pb is not None
    x0, x1 = app._tl_x
    app._on_timeline(SimpleNamespace(x=(x0 + x1) / 2))
    app._do_timeline_seek()
    assert abs(pb.frame - (N_FRAMES - 1) / 2) <= 1


def test_app_close_and_reopen(tk_root, app):
    app.open_scene("41069025")
    app.close_scene()
    assert app.scene is None and app.pb is None and app.reader is None
    assert app.player is None and app.picker.winfo_manager() == "pack"
    app.open_scene("41069025")
    assert app.pb is not None and app.pb.frame == 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_parse_args_defaults():
    args = iv.parse_args([])
    assert args.root == iv.DEFAULT_ROOT and args.meta == iv.DEFAULT_META
    assert (args.scene, args.source, args.qtype, args.subset) == (
        None,
        None,
        None,
        "full",
    )


def test_load(data_dir):
    root, meta = str(data_dir.root), str(data_dir.meta)
    args = iv.parse_args(
        ["--root", root, "--meta", meta, "--scene", "scene02", "--type"]
        + ["route_planning", "--subset", "debiased"]
    )
    ds, flt, scene = iv.load(args)
    assert scene == "scene0251_00" and ds.meta
    assert flt == Filter(None, "route_planning", "debiased")


def test_load_subset_needs_pruned_ids(data_dir, tmp_path):
    shutil.copy(data_dir.root / "test.jsonl", tmp_path / "test.jsonl")
    with pytest.raises(FileNotFoundError, match="pruned_ids.txt"):
        iv.load(iv.parse_args(["--root", str(tmp_path), "--subset", "debiased"]))


def test_main_exits_on_bad_input(data_dir, tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        iv.main(["--root", str(tmp_path)])
    with pytest.raises(SystemExit, match="No scene"):
        iv.main(["--root", str(data_dir.root), "--scene", "nope"])


# --------------------------------------------------------------------------- #
# Frame mode
# --------------------------------------------------------------------------- #
def test_sample_frames_matches_lmms_eval_linspace():
    np = pytest.importorskip("numpy")
    for k in (1, 2, 8, 16, 32):
        for n in range(1, 3000):
            want = np.linspace(0, n - 1, k, dtype=int).tolist()
            assert iv.sample_frames(n, k) == want, (n, k)


def test_sample_frames_examples():
    assert iv.sample_frames(311) == list(range(0, 311, 10))
    s = iv.sample_frames(847)
    assert len(s) == 32 and s[0] == 0 and s[-1] == 846
    short = iv.sample_frames(5)  # fewer frames than samples: repeats
    assert len(short) == 32 and sorted(set(short)) == [0, 1, 2, 3, 4]
    assert iv.sample_frames(0) == [0] * 32
    assert iv.sample_frames(100, 0) == []


@pytest.fixture
def fm() -> Playback:
    """311 frames at 10 fps: the 32 sampled frames are 0, 10, ..., 310 (1 s apart)."""
    p = Playback(FPS, 311)
    p.set_frame_mode(True)
    return p


def test_frame_mode_snaps_to_sampled_frames():
    p = Playback(FPS, 311)
    p.seek(26)
    p.set_frame_mode(True)
    assert (p.si, p.frame) == (3, 30)
    p.seek(14)
    assert (p.si, p.frame) == (1, 10)
    p.seek(15)  # halfway: the earlier one
    assert p.frame == 10
    p.seek(1000)
    assert (p.si, p.frame) == (31, 310) and p.at_end
    p.set_frame_mode(False)
    p.step(1)
    assert p.frame == 311 - 1  # clamped; normal frames again
    p.step(-3)
    assert p.frame == 307


def test_frame_mode_steps_and_skips_between_sampled_frames(fm):
    fm.play_pause()
    fm.step(1)
    assert fm.paused and (fm.si, fm.frame) == (1, 10)
    fm.step(-5)
    assert fm.frame == 0
    fm.skip(5.0)
    assert (fm.si, fm.frame) == (5, 50)
    fm.skip(0.2)  # nearest sampled frame is this one: move one anyway
    assert fm.frame == 60
    fm.skip(-0.2)
    assert fm.frame == 50
    fm.skip(-100)
    assert fm.frame == 0


def test_frame_mode_plays_a_slideshow(fm):
    assert fm.rate == iv.SLIDE_FPS
    fm.faster()
    assert fm.rate == iv.SLIDE_FPS * 1.5
    fm.play_pause()
    assert fm.advance(3) == 30 and fm.si == 3
    assert fm.advance(100) == 310 and fm.paused and fm.at_end
    fm.play_pause()  # at the end: from the first sampled frame
    assert fm.frame == 0 and fm.si == 0 and not fm.paused
    fm.set_frame_mode(False)
    assert fm.rate == FPS * 1.5


def test_frame_mode_end_at_resamples(fm):
    fm.seek(200)
    fm.end_at(149)  # the decoder has no frames past 149
    assert fm.n_frames == 150 and fm.sample == iv.sample_frames(150)
    assert fm.frame in fm.sample and fm.frame <= 149 and fm.paused


def test_frame_mode_on_a_short_video():
    p = Playback(FPS, 5)
    p.set_frame_mode(True)
    assert p.nearest_sample(2) == p.sample.index(2)
    p.play_pause()
    p.advance(100)
    assert p.frame == 4 and p.at_end


def test_position_text(fm):
    fm.step(2)
    assert iv.position_text(fm) == (
        "sampled frame 3/32   (video frame 20, 00:02.0 / 00:31.1)"
    )
    fm.set_frame_mode(False)
    fm.step(1)
    assert iv.position_text(fm) == "00:02.1 / 00:31.1   frame 21"


def test_app_frame_mode(tk_root, ds, data_dir):
    a = iv.App(tk_root, ds, frame_mode=True)
    try:
        a.open_scene("41069025")
        pb = a.pb
        assert pb is not None and pb.frame_mode and a.frame_var.get()
        assert pb.sample == iv.sample_frames(N_FRAMES)
        assert a.time_lbl.cget("text").startswith("sampled frame 1/32")
        a.step_frames(1)
        assert pb.frame == pb.sample[1]
        assert shown_frame(a, data_dir.means) == pb.sample[1]
        ticks = len(a.timeline.find_all()) - 3  # minus bar, progress, playhead
        assert ticks == len(set(pb.sample))

        a.play_pause()
        a._last -= 1.0  # 1 s at 2 sampled frames per second
        a._tick()
        assert pb.si == 3

        a._on_key(a.keys["<KeyPress-f>"])  # off: the whole video again
        assert not pb.frame_mode and not a.frame_var.get() and not a.frame_mode
        assert a.time_lbl.cget("text").endswith(f"frame {pb.frame}")
        a.set_frame_mode(True)
        a.next_scene(1)  # kept for the next scene (no video: just the flag)
        assert a.scene == "41069043" and a.frame_mode and a.frame_var.get()
        a.toggle_frame_mode()
        assert not a.frame_mode
        a.next_scene(-1)
        assert a.pb is not None and not a.pb.frame_mode
    finally:
        a.close_scene()


def test_app_frame_count(tk_root, ds):
    a = iv.App(tk_root, ds, frame_mode=True, n_sampled=8)
    try:
        a.open_scene("41069025")
        assert a.pb is not None and len(a.pb.sample) == 8
        assert a.frame_check.cget("text") == "only the 8 model frames (f)"
    finally:
        a.close_scene()


def test_parse_args_frame_options():
    args = iv.parse_args([])
    assert (args.frame_mode, args.frames) == (False, 32)
    args = iv.parse_args(["--frame-mode", "--frames", "16"])
    assert (args.frame_mode, args.frames) == (True, 16)
    with pytest.raises(SystemExit):
        iv.parse_args(["--frames", "0"])


# --------------------------------------------------------------------------- #
# Generations
# --------------------------------------------------------------------------- #
ANSWERS = {  # question id -> raw model output (3 has none; 999 is no question)
    0: "3",  # gt 4: MRA 0.6, exactly on a threshold
    1: "A. left",  # gt B
    2: "26.4",  # gt 26.4
    4: "C",  # gt C
    6: "B.",  # gt A
    9: "two",  # gt 2: not a number
    999: "A",
}


def gen_record(qid: int, raw: str, new_format: bool) -> dict:
    r = next((r for r in ROWS if r["id"] == qid), None) or row(
        qid, "scannet", "nowhere", "route_planning", "?", "A", ["A. a"]
    )
    q = Question.from_json(r, None)
    metric = "accuracy" if q.is_mca else "MRA:.5:.95:.05"
    score = dict(
        r, prediction=raw, **{metric: iv.score_answer(q, iv.parse_answer(raw))}
    )
    if new_format:
        return {
            "doc_id": qid,
            "target": r["ground_truth"],
            "filtered_resps": [raw],
            "vsibench_score": score,
            "input": f"prompt {qid}",
        }
    return {
        "doc_id": qid,
        "doc": score,
        "target": r["ground_truth"],
        "arguments": [f"prompt {qid}", {"max_new_tokens": 16}, qid, "vsibench", "test"],
        "resps": [[raw]],
        "filtered_resps": [raw],
        "vsibench_score": score,
    }


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> SimpleNamespace:
    """A run folder in each lmms-eval log format."""
    base = tmp_path_factory.mktemp("runs")
    old = base / "run-old" / "vsibench" / "1130_1737_model_args_ae5b93"
    old.mkdir(parents=True)
    log = {
        "args": {
            "model": "llava_vid",
            "model_args": "pretrained=lmms-lab/Some-Model,max_frames_num=32",
            "log_samples_suffix": "my_model_32f",
        },
        "logs": [gen_record(i, raw, False) for i, raw in ANSWERS.items()],
    }
    (old / "vsibench.json").write_text(json.dumps(log), encoding="utf-8")
    (old / "results.json").write_text("{}")
    new = base / "run-new" / "vsibench" / "org__Model"
    new.mkdir(parents=True)
    lines = [json.dumps(gen_record(i, raw, True)) for i, raw in ANSWERS.items()]
    (new / "20261201_090838_samples_vsibench.jsonl").write_text("\n".join(lines))
    results = {"model_name": "org/Model", "config": {"model_args": "x=1"}}
    (new / "20261201_090838_results.json").write_text(json.dumps(results))
    return SimpleNamespace(
        old=old / "vsibench.json",
        new=new / "20261201_090838_samples_vsibench.jsonl",
        old_run=base / "run-old",
        base=base,
    )


@pytest.fixture
def gds(ds, runs) -> Dataset:
    """The dataset with the old-format answers attached."""
    ds.attach(iv.Generations(runs.old))
    return ds


def qid(ds: Dataset, i: int) -> Question:
    return next(q for q in ds.questions if q.id == i)


def test_parse_answer():
    assert iv.parse_answer("A. left") == "A"
    assert iv.parse_answer("B.") == "B"
    assert iv.parse_answer("26.4 m") == "26.4"
    assert iv.parse_answer("The answer is C.") == "The"
    assert iv.parse_answer("") == ""


def test_mra_matches_lmms_eval():
    np = pytest.importorskip("numpy")

    def lmms_eval_mra(pred: float, target: float) -> float:  # its utils.py
        start, end, interval = 0.5, 0.95, 0.05
        conf = np.linspace(start, end, int((end - start) / interval + 2))
        return float((abs(pred - target) / target <= 1 - conf).mean())

    assert iv.mra(3, 4) == 0.6
    assert iv.mra(4, 4) == 1.0
    assert iv.mra(8, 4) == 0.0
    assert iv.mra(0, 0) == 1.0
    for gt in (1, 2, 2.9, 4, 10, 26.4, 173):
        for i in range(400):
            pred = i * gt / 100
            assert iv.mra(pred, gt) == lmms_eval_mra(pred, gt), (pred, gt)


def test_score_answer(ds):
    mca = qid(ds, 4)  # gt C
    assert iv.score_answer(mca, "C") == iv.score_answer(mca, "c") == 1.0
    assert iv.score_answer(mca, "C.") == 0.0  # lmms-eval strips the "." first
    na = qid(ds, 0)  # gt 4
    assert iv.score_answer(na, "3") == 0.6
    assert iv.score_answer(na, "three") == 0.0


@pytest.mark.parametrize("fmt", ["old", "new"])
def test_generations_formats(runs, fmt):
    gen = iv.Generations(getattr(runs, fmt))
    assert gen.model == {"old": "my_model_32f", "new": "org/Model"}[fmt]
    assert sorted(gen.records) == sorted(ANSWERS)
    q = Question.from_json(ROWS[1], None)
    p = gen.prediction(q, gen.records[1])
    assert (p.raw, p.parsed, p.score, p.verdict) == ("A. left", "A", 0.0, "wrong")
    assert (p.ground_truth, p.prompt) == ("B", "prompt 1")


def test_generations_model_name_fallbacks(runs, tmp_path):
    d = json.loads(runs.old.read_text(encoding="utf-8"))
    del d["args"]["log_samples_suffix"]
    p = tmp_path / "a" / "vsibench.json"
    p.parent.mkdir()
    p.write_text(json.dumps(d))
    assert iv.Generations(p).model == "lmms-lab/Some-Model"
    d["args"]["model_args"] = "pretrained=/pvc/models/Local-8B,max_frames_num=32"
    p.write_text(json.dumps(d))
    assert iv.Generations(p).model == "Local-8B"
    shutil.copy(runs.new, tmp_path / "x_samples_vsibench.jsonl")  # no results.json
    assert iv.Generations(tmp_path / "x_samples_vsibench.jsonl").model == tmp_path.name


def test_find_generation_file(runs, tmp_path):
    assert iv.find_generation_file(runs.old_run) == runs.old
    assert iv.find_generation_file(runs.new) == runs.new
    with pytest.raises(ValueError, match="Several"):
        iv.find_generation_file(runs.base)
    with pytest.raises(FileNotFoundError, match="No vsibench.json"):
        iv.find_generation_file(tmp_path)
    with pytest.raises(FileNotFoundError):
        iv.find_generation_file(tmp_path / "nope.json")


def test_generations_without_logs(tmp_path):
    p = tmp_path / "vsibench.json"
    p.write_text(json.dumps({"results": {}}))
    with pytest.raises(ValueError, match="logs"):
        iv.Generations(p)


def test_attach(gds):
    assert gds.gen is not None and gds.gen.unmatched == [999]
    scores = {q.id: q.pred.score if q.pred else None for q in gds.questions}
    assert scores == {0: 0.6, 1: 0.0, 2: 1.0, 3: None, 4: 1.0, 6: 0.0, 9: 0.0}
    verdicts = {q.id: q.pred.verdict for q in gds.questions if q.pred}
    assert verdicts[0] == "partial" and verdicts[2] == "right"


def test_stored_scores_win_and_missing_ones_are_computed(ds):
    q = qid(ds, 4)  # gt C
    r = gen_record(4, "D", False)
    r["vsibench_score"]["accuracy"] = 1.0  # what the run's own scorer said
    assert iv.Generations.prediction(q, r).score == 1.0
    del r["vsibench_score"]["accuracy"]  # (the same dict as r["doc"])
    assert iv.Generations.prediction(q, r).score == 0.0


def test_scores(gds):
    qs = gds.questions
    assert iv.type_scores(qs) == {
        "object_counting": pytest.approx(0.3),
        "room_size_estimation": 1.0,
        "object_rel_direction_easy": 0.0,
        "route_planning": 1.0,
        "obj_appearance_order": 0.0,
    }
    assert iv.overall_score(qs) == pytest.approx(0.46)
    assert iv.mean_score(qs) == pytest.approx(2.6 / 6)
    assert iv.overall_score([q for q in qs if q.pruned is False]) == pytest.approx(
        2.3 / 3
    )
    assert iv.overall_score([]) is None and iv.mean_score([]) is None


def test_overall_averages_the_relative_directions_first():
    def q(t: str, score: float) -> Question:
        p = iv.Prediction("x", "x", score)
        return Question(0, "s", "x", t, "?", ["A. a"], "A", pred=p)

    qs = [
        q("object_rel_direction_easy", 1.0),
        q("object_rel_direction_medium", 0.0),
        q("object_rel_direction_hard", 0.5),
        q("object_counting", 1.0),
    ]
    assert iv.overall_score(qs) == pytest.approx(0.75)  # not the 0.625 of 4 types


def test_filter_by_result(gds):
    def ids(result: str) -> list[int]:
        return sorted(q.id for q in gds.questions if Filter(result=result).keep(q))

    assert ids("right") == [2, 4]
    assert ids("partial") == [0]
    assert ids("wrong") == [1, 6, 9]
    assert ids("missing") == [3]
    assert Filter(qtype="object_counting", result="wrong").describe() == (
        "object_counting, model wrong"
    )


def test_scene_rows_score(gds, ds):
    rows = {r.scene: r for r in iv.scene_rows(gds, Filter())}
    assert rows["41069025"].score == pytest.approx(1.6 / 3)
    assert rows["scene0251_00"].score == 1.0  # its other question has no answer
    wrong = iv.scene_rows(gds, Filter(result="wrong"))
    assert [r.scene for r in wrong] == ["41069025", "41069043", "45b0dac5e3"]
    assert iv.pct(None) == "-" and iv.pct(0.4567) == "45.7" and iv.pct(1, 0) == "100"


def test_model_cell(gds):
    cells = {q.id: iv.model_cell(q) for q in gds.questions}
    assert cells == {
        0: ("3 (60%)", "partial"),
        1: ("A ✗", "bad"),
        2: ("26.4 (100%)", "ok"),
        3: ("-", "none"),
        4: ("C ✓", "ok"),
        6: ("B ✗", "bad"),
        9: ("two (0%)", "bad"),
    }


def test_question_lines_model_wrong_choice(gds):
    lines = iv.question_lines(qid(gds, 1), with_model=True)  # gt B, model A
    assert lines[1:] == [
        ("✗\tA. left   ← model\n", "wrong"),
        ("✓\tB. right   ← correct\n", "correct"),
        ("\n", ""),
        ("Model answered A: wrong (correct: B)\n", "model_bad"),
        ("raw output: A. left\n", "raw"),
    ]


def test_question_lines_model_right_choice(gds):
    lines = iv.question_lines(qid(gds, 4))
    assert ("✓\tC. Turn Left, Turn Right   ← correct + model\n", "correct") in lines
    assert lines[-1] == ("Model answered C: correct\n", "model_ok")
    assert not any(tag in ("raw", "wrong") for _, tag in lines)


def test_question_lines_model_numbers(gds):
    assert iv.question_lines(qid(gds, 0))[-1] == (
        "Model answered 3: MRA 0.60, 25% off (answer 4)\n",
        "model_partial",
    )
    assert iv.question_lines(qid(gds, 2))[-1] == (
        "Model answered 26.4 m²: MRA 1.00, 0% off (answer 26.4 m²)\n",
        "model_ok",
    )
    assert iv.question_lines(qid(gds, 9))[-1] == (
        "Model answered two: MRA 0.00 (answer 2)\n",
        "model_bad",
    )


def test_question_lines_without_an_answer(gds):
    q = qid(gds, 3)
    assert iv.question_lines(q)[-1][1] == "answer"  # no generation file: as before
    assert iv.question_lines(q, with_model=True)[-1] == (
        "Model: no answer for this question\n",
        "model_none",
    )


def test_question_lines_flags_ground_truth_mismatch_and_long_raw(ds):
    q = qid(ds, 4)  # gt C
    q.pred = iv.Prediction("x" * 500, "x" * 500, None, ground_truth="B")
    lines = iv.question_lines(q, max_raw=50)
    assert ("Model answered " + "x" * 500 + ": unscored\n", "model_none") in lines
    assert not any(tag == "raw" for _, tag in lines)  # raw == parsed
    q.pred = iv.Prediction("x " + "y" * 500, "x", 0.0, ground_truth="B")
    lines = iv.question_lines(q, max_raw=50)
    raw = next(t for t, tag in lines if tag == "raw")
    assert raw.endswith("...\n") and len(raw) == len("raw output: ") + 50 + 1
    assert any(tag == "warn" and "B in the generation file" in t for t, tag in lines)


def label_texts(widget) -> list[str]:
    out = []
    for w in widget.winfo_children():
        if w.winfo_class() == "TLabel":
            out.append(str(w.cget("text")))
        out += label_texts(w)
    return out


def test_app_with_generations(tk_root, gds):
    a = iv.App(tk_root, gds)
    try:
        assert "my_model_32f" in tk_root.title()
        texts = label_texts(a.picker)
        assert any(
            t.startswith("model my_model_32f   |   answers to 6/7 questions")
            and "(1 more match no question)" in t
            and "lmms-eval overall 46.0, Debiased 76.7" in t
            for t in texts
        ), texts
        assert a.count_lbl.cget("text") == "4 scenes, 7 questions, overall 46.0"
        assert row_values(a, "41069025")[-1] == "53"
        assert "route_planning (1)  100.0" in a._choices["type"]

        a._vars["model"].set("wrong")
        a._on_filter()
        assert a.flt == Filter(result="wrong")
        assert a.picker_tree.get_children() == ("41069025", "41069043", "45b0dac5e3")
        a.set_filter(Filter(result="partial"))
        assert a._vars["model"].get() == "partial"
        assert a.picker_tree.get_children() == ("41069025",)

        a.set_filter(Filter())
        a.open_scene("41069025")
        assert tk_root.title() == "VSI-Bench | my_model_32f | 41069025"
        assert "model 53%" in " ".join(label_texts(a.player))
        rows = [a.qtree.item(i) for i in a.qtree.get_children()]
        assert [r["values"][2] for r in rows] == ["3 (60%)", "26.4 (100%)", "A ✗"]
        assert [r["tags"] for r in rows] == [["partial"], ["ok"], ["bad"]]
        assert "Model answered 3: MRA 0.60, 25% off (answer 4)" in panel_text(a)
        a.browse(2)
        assert "Model answered A: wrong (correct: B)" in panel_text(a)
        assert "Scene" in panel_text(a)  # the meta info still follows
    finally:
        a.close_scene()


def test_app_without_generations_has_no_model_parts(tk_root, ds):
    a = iv.App(tk_root, ds)
    try:
        assert "model" not in a._vars and tk_root.title() == "VSI-Bench"
        a.open_scene("41069025")
        assert len(a.qtree["columns"]) == 3
        assert "Model" not in panel_text(a)
    finally:
        a.close_scene()


def test_load_with_generations(data_dir, runs):
    args = iv.parse_args(
        [str(runs.old_run), "--root", str(data_dir.root), "--result", "wrong"]
    )
    ds, flt, _ = iv.load(args)
    assert ds.gen is not None and ds.gen.path == runs.old
    assert flt == Filter(result="wrong")
    assert iv.parse_args([]).gen is None


def test_load_generation_errors(data_dir, runs, tmp_path):
    root = ["--root", str(data_dir.root)]
    with pytest.raises(ValueError, match="needs a generation file"):
        iv.load(iv.parse_args([*root, "--result", "wrong"]))
    with pytest.raises(SystemExit, match="not found"):
        iv.main([str(tmp_path / "nope.json"), *root])
    with pytest.raises(SystemExit, match="Several"):
        iv.main([str(runs.base), *root])
