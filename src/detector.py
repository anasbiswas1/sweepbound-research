"""Scout and verifier detectors: YOLO fine-tuning on the indexed datasets and a resumable score cache.

The cache holds, per image and model, every person detection at confidence 0.001 or above as [x1, y1, x2, y2, score]
in pixels of the original image. Later notebooks match these to the ground-truth boxes of the index; nothing here
decides what a miss is."""
from __future__ import annotations

import csv
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import config
import data_index


def _log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def device():
    try:
        import torch
        return 0 if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


def models_dir() -> Path:
    d = config.DATA / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def scores_dir() -> Path:
    d = config.DATA / "scores"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------------------------------------- training set export
def split_by_group(records: list, val_frac: float, seed: int):
    groups = sorted({r["group"] for r in records})
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_val = max(1, int(round(len(groups) * val_frac))) if len(groups) > 1 else 0
    val_groups = set(groups[:n_val])
    train = [r for r in records if r["group"] not in val_groups]
    val = [r for r in records if r["group"] in val_groups]
    return train, val


def _resize_copy(src: Path, dst: Path, imgsz: int):
    import cv2
    im = cv2.imread(str(src))
    if im is None:
        return None
    h, w = im.shape[:2]
    s = min(1.0, imgsz / max(h, w))
    if s < 1.0:
        im = cv2.resize(im, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return s


def export_yolo(records: list, name: str, out_root: Path, imgsz: int, val_frac: float, max_train: int, max_val: int,
                seed: int) -> dict:
    """Writes resized copies and YOLO labels (class 0 = person) under out_root/name; returns the data.yaml path and
    counts. Idempotent: images already present are not rewritten."""
    out = Path(out_root) / name
    train, val = split_by_group(records, val_frac, seed)
    rng = random.Random(seed + 1)
    rng.shuffle(train); rng.shuffle(val)
    train, val = train[:max_train], val[:max_val]
    counts = {}
    for split, recs in (("train", train), ("val", val)):
        img_dir, lab_dir = out / "images" / split, out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True); lab_dir.mkdir(parents=True, exist_ok=True)
        n = 0
        for r in recs:
            src = data_index.datasets_root() / r["path"]
            stem = r["image_id"].replace(":", "__").replace("/", "__")
            stem = Path(stem).with_suffix("").name
            dst = img_dir / (stem + ".jpg")
            if not dst.exists():
                if _resize_copy(src, dst, imgsz) is None:
                    continue
            w, h = r["width"], r["height"]
            lines = []
            for x1, y1, x2, y2 in r["boxes"]:
                bw, bh = (x2 - x1) / w, (y2 - y1) / h
                cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
                if bw > 0 and bh > 0:
                    lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            (lab_dir / (stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
            n += 1
        counts[split] = n
    yaml_path = out / "data.yaml"
    yaml_path.write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n")
    return {"yaml": str(yaml_path), "train": counts["train"], "val": counts["val"],
            "train_groups": len({r['group'] for r in train}), "val_groups": len({r['group'] for r in val})}


# ------------------------------------------------------------------------------------------------------------ train
def _results_rows(run_dir: Path):
    f = run_dir / "results.csv"
    if not f.exists():
        return []
    with open(f) as fh:
        return [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(fh)]


def train(name: str, data_yaml: str, base: str, epochs: int, imgsz: int, batch, seed: int) -> dict:
    """Fine-tunes base on data_yaml into data/models/<name>, resuming from last.pt if a run was interrupted.
    Returns the final validation metrics from results.csv."""
    from ultralytics import YOLO
    run_dir = models_dir() / name
    last, best = run_dir / "weights" / "last.pt", run_dir / "weights" / "best.pt"
    rows = _results_rows(run_dir)
    finished = len(rows) >= epochs and best.exists()
    if not finished:
        dev = device()
        if last.exists() and rows:
            _log("resuming", name, "from epoch", len(rows))
            model = YOLO(str(last))
            model.train(resume=True, device=dev)
        else:
            base_dir = models_dir() / "base"
            base_dir.mkdir(parents=True, exist_ok=True)
            cwd = Path.cwd()
            os.chdir(base_dir)                            # pretrained weights are fetched into data/models/base, never the repo root
            try:
                model = YOLO(str(base_dir / base) if (base_dir / base).exists() else base)
            finally:
                os.chdir(cwd)
            model.train(data=data_yaml, epochs=epochs, imgsz=imgsz, batch=batch, device=dev, project=str(models_dir()),
                        name=name, exist_ok=True, seed=seed, deterministic=False, workers=2, plots=False, verbose=False,
                        patience=max(5, epochs), close_mosaic=max(1, epochs // 4))
        rows = _results_rows(run_dir)
    final = rows[-1] if rows else {}
    metrics = {k: float(v) for k, v in final.items() if k.startswith("metrics/")}
    return {"name": name, "epochs_done": len(rows), "epochs": epochs, "best": str(best), "last": str(last), "metrics": metrics}


# ---------------------------------------------------------------------------------------------------------- inference
def cache_path(dataset: str, model_name: str) -> Path:
    return scores_dir() / f"{dataset}__{model_name}.jsonl"


def cached_ids(path: Path) -> set:
    if not path.exists():
        return set()
    with open(path) as f:
        return {json.loads(line)["image_id"] for line in f if line.strip()}


def read_scores(dataset: str, model_name: str) -> dict:
    p = cache_path(dataset, model_name)
    out = {}
    if p.exists():
        with open(p) as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    out[d["image_id"]] = d["dets"]
    return out


def infer(records: list, dataset: str, model_name: str, weights: str, imgsz: int, batch: int = 16, conf: float = 0.001,
          max_images: int | None = None, flush_every: int = 500) -> dict:
    """Runs the detector over every indexed image not yet in the cache and appends the detections.
    Resumable: the cache file is the state."""
    from ultralytics import YOLO
    path = cache_path(dataset, model_name)
    done = cached_ids(path)
    todo = [r for r in records if r["image_id"] not in done]
    if max_images:
        todo = todo[:max_images]
    if not todo:
        return {"dataset": dataset, "model": model_name, "cached": len(done), "new": 0}
    model = YOLO(weights)
    dev = device()
    root = data_index.datasets_root()
    n_new, buf, t0 = 0, [], time.time()
    with open(path, "a") as f:
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            paths = [str(root / r["path"]) for r in chunk]
            results = model.predict(source=paths, imgsz=imgsz, conf=conf, iou=0.6, max_det=300, classes=[0], device=dev,
                                    verbose=False, stream=False)
            for r, res in zip(chunk, results):
                dets = []
                if res.boxes is not None and len(res.boxes):
                    xyxy = res.boxes.xyxy.cpu().numpy(); sc = res.boxes.conf.cpu().numpy()
                    dets = [[float(a), float(b), float(c), float(d), float(s)] for (a, b, c, d), s in zip(xyxy, sc)]
                buf.append(json.dumps({"image_id": r["image_id"], "dets": dets}))
                n_new += 1
            if len(buf) >= flush_every:
                f.write("\n".join(buf) + "\n"); f.flush(); buf = []
                _log(f"  {dataset}/{model_name}: {n_new}/{len(todo)} images, {n_new / (time.time() - t0):.1f} img/s")
        if buf:
            f.write("\n".join(buf) + "\n")
    return {"dataset": dataset, "model": model_name, "cached": len(done) + n_new, "new": n_new,
            "img_per_s": n_new / max(1e-9, time.time() - t0)}


# ----------------------------------------------------------------------------------------------- matching utilities
def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match_scores(boxes: list, dets: list, thr: float = None) -> list:
    """For each ground-truth box, the highest detection score among detections overlapping it at IoU >= thr, else 0."""
    thr = config.IOU_MATCH if thr is None else thr
    out = []
    for b in boxes:
        best = 0.0
        for d in dets:
            if iou(b, d[:4]) >= thr and d[4] > best:
                best = d[4]
        out.append(best)
    return out


def false_alarm_score(boxes: list, dets: list, thr: float = None) -> float:
    """Highest detection score among detections that overlap no ground-truth box."""
    thr = config.IOU_MATCH if thr is None else thr
    best = 0.0
    for d in dets:
        if all(iou(b, d[:4]) < thr for b in boxes) and d[4] > best:
            best = d[4]
    return best
