"""Small synthetic stand-ins for the raw datasets, in the same folder and annotation layouts, used by the tests and
by fixture-mode runs of the notebooks. Images are plain backgrounds with bright rectangles standing in for people."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

import config


def _img(w, h, rng, boxes, dark=False):
    base = 40 if dark else 150
    im = np.full((h, w, 3), base, dtype=np.uint8)
    noise = rng.integers(0, 30, size=(h, w, 3), dtype=np.uint8)
    im = np.clip(im.astype(int) + noise, 0, 255).astype(np.uint8)
    for x1, y1, x2, y2 in boxes:
        im[int(y1):int(y2), int(x1):int(x2)] = (230, 60, 60)
    return im


def _rand_boxes(rng, w, h, n, size):
    out = []
    for _ in range(n):
        bw, bh = size, int(size * 1.6)
        x1 = int(rng.integers(0, max(1, w - bw))); y1 = int(rng.integers(0, max(1, h - bh)))
        out.append([x1, y1, x1 + bw, y1 + bh])
    return out


def build_all(root: Path | None = None, seed: int = None) -> dict:
    import cv2
    root = Path(root or config.DATASETS)
    seed = config.NS_FIXTURE if seed is None else seed
    rng = np.random.default_rng(seed)
    out = {}
    W, H = 640, 360

    # SeaDronesSee: two COCO files (detection train/val) and one tracking file with altitude per frame
    sds = root / "seadronessee" / "unpacked"
    (sds / "images").mkdir(parents=True, exist_ok=True)
    cats = [{"id": 1, "name": "swimmer"}, {"id": 2, "name": "boat"}]
    for fname, n_img, mot in (("instances_train.json", 24, False), ("instances_val.json", 8, False), ("instances_mot_train.json", 16, True)):
        images, anns = [], []
        for i in range(n_img):
            alt = float(rng.choice([15, 45, 80, 150]))
            vid = i % 2
            boxes = _rand_boxes(rng, W, H, int(rng.integers(0, 3)), max(6, int(60 * 30 / alt)))
            name = f"{fname[:-5]}_{i:04d}.jpg"
            cv2.imwrite(str(sds / "images" / name), _img(W, H, rng, boxes, dark=(i % 5 == 0)))
            im = {"id": i, "file_name": name, "width": W, "height": H, "video_id": vid, "frame_index": i // 2,
                  "meta": {"altitude": alt, "gimbal_pitch": -60.0, "date_time": f"2021-08-0{1 + vid}T10:{i % 60:02d}:00"}}
            images.append(im)
            for j, b in enumerate(boxes):
                a = {"id": len(anns), "image_id": i, "category_id": 1, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "area": 1.0}
                if mot:
                    a["track_id"] = vid * 10 + j
                anns.append(a)
        (sds / fname).write_text(json.dumps({"images": images, "annotations": anns, "categories": cats}))
    out["seadronessee"] = {"images": 48}

    # WiSARD v1 layout: '<yymmdd>_<site>_<drone>_<IR|VIS>_<n>' sequence folders, JPEG frames with YOLO labels and a
    # count.txt; the visual sequence n pairs with the thermal sequence n+1 (same frame count). One flight day is dark.
    wis = root / "wisard" / "WiSARDv1"
    for date, site, dark in (("200101", "Fields", False), ("200102", "Ridge", True), ("200103", "Lake", False), ("200104", "Quarry", True),
                             ("200105", "Marsh", False), ("200106", "Pass", True)):
        for mod, seq in (("VIS", 3), ("IR", 4)):
            d = wis / f"{date}_{site}_Enterprise_{mod}_{seq:04d}"
            d.mkdir(parents=True, exist_ok=True)
            for i in range(20):
                boxes = _rand_boxes(rng, W, H, int(rng.integers(1, 3)), 18)
                cv2.imwrite(str(d / f"DJI_{seq:04d}_{i:08d}.jpeg"), _img(W, H, rng, boxes, dark=(dark or mod == "IR")))
                lines = [f"0 {(b[0] + b[2]) / 2 / W:.6f} {(b[1] + b[3]) / 2 / H:.6f} {(b[2] - b[0]) / W:.6f} {(b[3] - b[1]) / H:.6f}" for b in boxes]
                (d / f"DJI_{seq:04d}_{i:08d}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            (d / "count.txt").write_text("number of humans: 20\n number of images: 20\n")
    out["wisard"] = {"images": 240}

    # MOBDrone: two short videos, a person COCO file whose image names carry the clip and the frame number
    mob = root / "mobdrone"
    (mob / "videos").mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    for clip, alt in (("DJI_clip_30m", 30), ("DJI_clip_60m", 60)):
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        vp = mob / "videos" / f"{clip}.avi"
        vw = cv2.VideoWriter(str(vp), fourcc, 30.0, (W, H))
        for fi in range(40):
            boxes = _rand_boxes(rng, W, H, 1, max(8, int(900 / alt)))
            vw.write(_img(W, H, rng, boxes))
            iid = len(images)
            images.append({"id": iid, "file_name": f"{clip}_{fi:06d}.PNG", "width": W, "height": H})   # the release names frames .PNG
            for b in boxes:
                anns.append({"id": len(anns), "image_id": iid, "category_id": 1, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "area": 1.0})
        vw.release()
    (mob / "annotations_person_coco_classes.json").write_text(json.dumps({"images": images, "annotations": anns, "categories": [{"id": 1, "name": "person"}]}))
    out["mobdrone"] = {"annotated_images": len(images)}

    # AFO: darknet layout across three parts
    afo = root / "afo"
    p1 = afo / "PART_1" / "PART_1"
    (p1 / "images").mkdir(parents=True, exist_ok=True); (p1 / "6categories").mkdir(parents=True, exist_ok=True)
    (afo / "PART_2" / "PART_2" / "images").mkdir(parents=True, exist_ok=True)
    names = ["human", "wind/sup-board", "boat", "buoy", "sailboat", "kayak"]
    (p1 / "6categories.names").write_text("\n".join(names) + "\n")
    splits = {"train": [], "validation": [], "test": []}
    for i in range(16):
        part_dir = (p1 / "images") if i < 8 else (afo / "PART_2" / "PART_2" / "images")
        boxes = _rand_boxes(rng, W, H, int(rng.integers(0, 3)), 14)
        name = f"{i % 3}_frame_{i:04d}.jpg"
        cv2.imwrite(str(part_dir / name), _img(W, H, rng, boxes))
        lines = [f"0 {(b[0] + b[2]) / 2 / W:.6f} {(b[1] + b[3]) / 2 / H:.6f} {(b[2] - b[0]) / W:.6f} {(b[3] - b[1]) / H:.6f}" for b in boxes]
        lines.append(f"2 0.5 0.5 0.1 0.1")
        (p1 / "6categories" / (Path(name).stem + ".txt")).write_text("\n".join(lines) + "\n")
        splits[("train", "validation", "test")[i % 3]].append(name)
    for s, lst in splits.items():
        (p1 / f"{s}.txt").write_text("\n".join(lst) + "\n")
    out["afo"] = {"images": 16}
    return out
