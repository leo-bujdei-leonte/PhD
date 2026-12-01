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
