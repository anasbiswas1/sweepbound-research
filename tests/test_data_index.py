"""Parser, matching and export checks for notebook 01, on the synthetic fixture datasets."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config  # noqa: E402
import data_index  # noqa: E402
import detector  # noqa: E402
import fixtures  # noqa: E402


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    root = tmp_path_factory.mktemp("raw")
    fixtures.build_all(root, seed=7)
    return root


def test_seadronessee_parser(raw):
    recs = data_index.parse_seadronessee(raw / "seadronessee")
    assert len(recs) == 48
    assert all(r["altitude_m"] is not None and r["altitude_source"] == "frame" for r in recs)
    mot = [r for r in recs if r["meta"]["mot"]]
    assert len(mot) == 16 and all(r["track_ids"] is not None and len(r["track_ids"]) == len(r["boxes"]) for r in mot)
    assert all(r["lum_mean"] is not None and 0 <= r["lum_mean"] <= 255 for r in recs)
    assert len({r["group"] for r in recs}) == 6            # 3 files x 2 videos


def test_wisard_parser(raw):
    recs = data_index.parse_wisard(raw / "wisard")
    assert len(recs) == 240
    assert {r["modality"] for r in recs} == {"rgb", "thermal"}
    assert len({r["group"] for r in recs}) == 6 and "200101_Fields_Enterprise" in {r["group"] for r in recs}
    pairs = {}
    for r in recs:
        pairs.setdefault(r["pair_id"], set()).add(r["modality"])
    assert all(v == {"rgb", "thermal"} for v in pairs.values()) and len(pairs) == 120
    assert all(r["meta"]["partner"] for r in recs)
    dark = [r["lum_mean"] for r in recs if r["group"].startswith("200102") and r["modality"] == "rgb"]
    light = [r["lum_mean"] for r in recs if r["group"].startswith("200101") and r["modality"] == "rgb"]
    assert sum(dark) / len(dark) < sum(light) / len(light)


def test_wisard_pairing_rule(tmp_path):
    # visual n pairs with thermal n+1 when counts agree; an unmatched sequence has no partner
    root = tmp_path / "w"
    for name, n in (("210924_FHL_Enterprise_VIS_0401", 5), ("210924_FHL_Enterprise_IR_0402", 5),
                    ("210924_FHL_Enterprise_VIS_0403", 9), ("210924_FHL_Enterprise_IR_0404", 9),
                    ("210924_FHL_Enterprise_IR_0127", 7), ("220109_Baker_Enterprise_VIS_1", 4), ("220109_Baker_Enterprise_IR_1", 4)):
        d = root / name; d.mkdir(parents=True)
        for i in range(n):
            (d / f"f_{i:04d}.jpg").write_bytes(b"")
    partner = data_index.wisard_pairs(data_index.wisard_sequences(root))
    assert partner["210924_FHL_Enterprise_VIS_0401"] == "210924_FHL_Enterprise_IR_0402"
    assert partner["210924_FHL_Enterprise_IR_0404"] == "210924_FHL_Enterprise_VIS_0403"
    assert partner["220109_Baker_Enterprise_VIS_1"] == "220109_Baker_Enterprise_IR_1"
    assert "210924_FHL_Enterprise_IR_0127" not in partner


def test_mobdrone_plan_extract_parse(raw):
    root = raw / "mobdrone"
    plan = data_index.mobdrone_frame_plan(root, stride=10)
    assert plan["annotated_images"] == 80 and plan["unmatched_clips"] == {}
    assert sum(len(e["frames"]) for e in plan["plan"].values()) == 8
    res = data_index.mobdrone_extract_frames(plan, root)
    assert res["written"] == 8 and res["missing_past_video_end"] == 0
    recs = data_index.parse_mobdrone(root, archives=root)
    assert len(recs) == 8 and {r["altitude_m"] for r in recs} == {30.0, 60.0}
    assert all(r["altitude_source"] == "clip" and len(r["boxes"]) == 1 for r in recs)


def test_mobdrone_materialise_cache(raw, tmp_path):
    # amendment 4: a local extraction root and a Drive-side archive folder; the second session reads the cached zip
    plan = data_index.mobdrone_frame_plan(raw / "mobdrone", stride=10)
    local = tmp_path / "local" / "mobdrone"
    res1 = data_index.mobdrone_materialise_frames(plan, root=local, archives=raw / "mobdrone")
    assert res1["written"] == 8 and (raw / "mobdrone" / "frames_stride10.zip").exists()
    import shutil; shutil.rmtree(local)
    res2 = data_index.mobdrone_materialise_frames(plan, root=local, archives=raw / "mobdrone")
    assert res2["written"] == 0 and res2["from_cache"] == 8
    assert len(data_index.parse_mobdrone(local, archives=raw / "mobdrone")) == 8


def test_afo_parser(raw):
    recs = data_index.parse_afo(raw / "afo")
    assert len(recs) == 16
    assert all(all(b[2] > b[0] and b[3] > b[1] for b in r["boxes"]) for r in recs)
    assert {r["meta"]["afo_split"] for r in recs} == {"train", "validation", "test"}
    assert all(len(r["boxes"]) <= 2 for r in recs)         # the non-person class line is excluded


def test_matching():
    assert abs(detector.iou([0, 0, 10, 10], [0, 0, 10, 10]) - 1.0) < 1e-9
    assert detector.iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    boxes = [[0, 0, 10, 10], [50, 50, 60, 60]]
    dets = [[1, 1, 10, 10, 0.9], [51, 51, 60, 60, 0.4], [100, 100, 110, 110, 0.7]]
    assert detector.match_scores(boxes, dets, 0.3) == [0.9, 0.4]
    assert detector.false_alarm_score(boxes, dets, 0.3) == 0.7
    assert detector.match_scores([[0, 0, 10, 10]], [], 0.3) == [0.0]


def test_split_and_export(raw, tmp_path):
    recs = data_index.parse_wisard(raw / "wisard")
    rgb = [r for r in recs if r["modality"] == "rgb"]
    train, val = detector.split_by_group(rgb, 0.5, 1)
    assert train and val and not ({r["group"] for r in train} & {r["group"] for r in val})
    old = config.DATASETS
    config.DATASETS = raw
    try:
        out = detector.export_yolo(rgb, "t", tmp_path, 128, 0.5, 100, 100, 1)
    finally:
        config.DATASETS = old
    assert out["train"] + out["val"] == 120
    labels = list((tmp_path / "t" / "labels" / "train").glob("*.txt"))
    assert labels and (tmp_path / "t" / "data.yaml").exists()
    for lab in labels:
        for line in lab.read_text().splitlines():
            vals = [float(x) for x in line.split()]
            assert vals[0] == 0 and all(0 <= v <= 1 for v in vals[1:])
