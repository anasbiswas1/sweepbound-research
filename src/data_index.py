"""Unified image index. Every dataset is parsed into one record per image:

  dataset, image_id, path (relative to config.DATASETS, the local extraction; amendment 4), width, height, modality ("rgb" | "thermal"),
  altitude_m (float or None), altitude_source ("frame" | "clip" | None), time_of_day (str or None),
  lum_mean (mean grey level 0..255 of the image), group (video, flight or clip used for splitting),
  frame_index (int or None), pair_id (str or None: same instant seen by two sensors, or same track across frames),
  boxes (person boxes [x1, y1, x2, y2] in pixels), track_ids (one per box or None), meta (dataset-specific extras).

Records are written to data/index/<dataset>.jsonl with a summary in data/index/<dataset>_summary.json. Nothing here
depends on the detector."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import config

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
PERSON_WORDS = ("person", "human", "swimmer", "people", "man", "pedestrian")


def index_dir() -> Path:
    d = config.DATA / "index"
    d.mkdir(parents=True, exist_ok=True)
    return d


def datasets_root() -> Path:
    return Path(config.DATASETS)


def archives_root() -> Path:
    return Path(config.ARCHIVES)


def image_size(path: Path):
    from PIL import Image
    with Image.open(path) as im:
        return int(im.width), int(im.height)


def lum_mean(path: Path):
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if im is None:
        im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return None if im is None else float(im.mean())


def is_person_name(name: str) -> bool:
    n = name.lower()
    return any(w in n for w in PERSON_WORDS)


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(datasets_root().resolve()))
    except ValueError:
        return str(p)


def record(dataset, path, width, height, modality="rgb", altitude_m=None, altitude_source=None, time_of_day=None,
           group="", frame_index=None, pair_id=None, boxes=None, track_ids=None, meta=None, lum=None):
    boxes = [[float(v) for v in b] for b in (boxes or [])]
    return {"dataset": dataset, "image_id": f"{dataset}:{_rel(path)}", "path": _rel(path), "width": int(width),
            "height": int(height), "modality": modality, "altitude_m": None if altitude_m is None else float(altitude_m),
            "altitude_source": altitude_source, "time_of_day": time_of_day,
            "lum_mean": lum if lum is not None else lum_mean(Path(path)), "group": str(group),
            "frame_index": None if frame_index is None else int(frame_index), "pair_id": pair_id, "boxes": boxes,
            "track_ids": track_ids, "meta": meta or {}}


def write_index(dataset: str, records: list, extra_summary: dict | None = None) -> dict:
    out = index_dir() / f"{dataset}.jsonl"
    tmp = out.with_suffix(".jsonl.tmp")
    with open(tmp, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    tmp.replace(out)
    summary = summarise(dataset, records)
    summary.update(extra_summary or {})
    (index_dir() / f"{dataset}_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def read_index(dataset: str) -> list:
    p = index_dir() / f"{dataset}.jsonl"
    if not p.exists():
        return []
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


def summarise(dataset: str, records: list) -> dict:
    alts = [r["altitude_m"] for r in records if r["altitude_m"] is not None]
    return {"dataset": dataset, "images": len(records), "images_with_person": sum(1 for r in records if r["boxes"]),
            "person_boxes": sum(len(r["boxes"]) for r in records), "modalities": dict(Counter(r["modality"] for r in records)),
            "groups": len({r["group"] for r in records}), "images_with_altitude": len(alts),
            "altitude_min": min(alts) if alts else None, "altitude_max": max(alts) if alts else None,
            "altitude_source": dict(Counter(str(r["altitude_source"]) for r in records)),
            "time_of_day": dict(Counter(str(r["time_of_day"]) for r in records)),
            "images_with_pair_id": sum(1 for r in records if r["pair_id"]),
            "images_with_track_ids": sum(1 for r in records if r["track_ids"]),
            "lum_mean_avg": (sum(r["lum_mean"] for r in records if r["lum_mean"] is not None) /
                             max(1, sum(1 for r in records if r["lum_mean"] is not None)))}


def _find_images(root: Path) -> dict:
    """file name -> path for every image under root (first occurrence wins)."""
    out = {}
    for p in root.rglob("*"):
        if p.suffix.lower() in IMG_EXT and p.name not in out:
            out[p.name] = p
    return out


def _meta_get(d: dict, *keys, default=None):
    """Reads a key from d, d['meta'] or d['source'] (SeaDronesSee keeps flight data under 'meta', provenance under 'source')."""
    for src in (d, d.get("meta") or {}, d.get("source") or {}):
        for k in keys:
            if k in src and src[k] not in (None, ""):
                return src[k]
    return default


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        m = re.search(r"-?\d+(\.\d+)?", str(v))
        return float(m.group()) if m else None


# ------------------------------------------------------------------------------------------------------ SeaDronesSee
def parse_seadronessee(root: Path | None = None, max_images: int | None = None) -> list:
    """COCO-style files (object detection and multi-object tracking). Person = any category whose name contains a
    person word (swimmer). Per-frame flight data (altitude, gimbal pitch, date_time, video id) comes from the image
    entry or its 'meta' block. Tracking files carry a track id per box."""
    root = root or (config.DATASETS / "seadronessee")
    name_to_path = _find_images(root)
    files = sorted(p for p in root.rglob("*.json") if "instances" in p.name.lower() or "annotations" in p.parent.name.lower())
    records, seen = [], set()
    for jf in files:
        try:
            d = json.loads(jf.read_text())
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(d, dict) or "images" not in d:
            continue
        cats = {c["id"]: c.get("name", "") for c in d.get("categories", [])}
        person_cats = {cid for cid, n in cats.items() if is_person_name(n)}
        by_image = defaultdict(list)
        for a in d.get("annotations", []):
            if a.get("category_id") in person_cats and a.get("bbox"):
                by_image[a["image_id"]].append(a)
        is_mot = any("track_id" in a or "instance_id" in a for a in d.get("annotations", [])[:200])
        for im in d["images"]:
            fname = Path(im["file_name"]).name
            p = name_to_path.get(fname)
            if p is None or p in seen:
                continue
            seen.add(p)
            anns = by_image.get(im["id"], [])
            boxes = [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in anns]
            tracks = [a.get("track_id", a.get("instance_id")) for a in anns] if is_mot else None
            video = _meta_get(im, "video_id", "video", "folder_name", default=None)
            src = im.get("source") or {}
            video = video if video is not None else src.get("folder_name", src.get("video", jf.stem))
            frame = _meta_get(im, "frame_index", "frame_no", "frame_id", "frame", default=None)
            if isinstance(frame, str):                     # ODv2 stores the source frame as a file name
                frame = _trailing_int(Path(frame).stem)
            alt = _num(_meta_get(im, "altitude", "height_above_takeoff(meter)", "altitude_m", "height_m", default=None))
            w, h = im.get("width"), im.get("height")
            if not (w and h):
                w, h = image_size(p)
            records.append(record("seadronessee", p, w, h, "rgb", alt, "frame" if alt is not None else None, None,
                                  group=f"{jf.stem}:{video}", frame_index=frame, pair_id=None, boxes=boxes, track_ids=tracks,
                                  meta={"file": jf.name, "gimbal_pitch": _num(_meta_get(im, "gimbal_pitch", "gimbal_pitch(degrees)")),
                                        "date_time": _meta_get(im, "date_time"), "lat": _num(_meta_get(im, "gps_latitude")),
                                        "lon": _num(_meta_get(im, "gps_longitude")), "mot": is_mot}))
            if max_images and len(records) >= max_images:
                return records
    return records


# ---------------------------------------------------------------------------------------------------------- WiSARD
def _read_yaml(p: Path) -> dict:
    try:
        import yaml
        d = yaml.safe_load(p.read_text())
        return d if isinstance(d, dict) else {"value": d}
    except Exception:  # noqa: BLE001
        out = {}
        for line in p.read_text().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip()
        return out


def _yolo_boxes(label_path: Path, w: int, h: int, person_classes=None):
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            c = int(float(parts[0])); cx, cy, bw, bh = (float(x) for x in parts[1:5])
        except ValueError:
            continue
        if person_classes is not None and c not in person_classes:
            continue
        boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return boxes


def _trailing_int(stem: str):
    m = re.search(r"(\d+)(?!.*\d)", stem)
    return int(m.group(1)) if m else None


_WISARD_SEQ = re.compile(r"^(?P<date>\d{6})_(?P<site>[^_]+)_(?P<drone>.+)_(?P<mod>IR|VIS)_(?P<seq>\d+)$", re.IGNORECASE)


def wisard_sequences(root: Path) -> list:
    """One entry per sequence folder of WiSARD v1: {folder, flight, modality, seq, images}. Folder names read
    '<yymmdd>_<site>_<drone>_<IR|VIS>_<n>'; flight = date, site and drone (the flight day on which both cameras flew)."""
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        m = _WISARD_SEQ.match(d.name)
        if not m:
            continue
        images = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)
        out.append({"folder": d, "flight": f"{m['date']}_{m['site']}_{m['drone']}", "site": m["site"], "date": m["date"],
                    "modality": "thermal" if m["mod"].upper() == "IR" else "rgb", "seq": int(m["seq"]), "images": images})
    return out


def wisard_pairs(sequences: list, max_count_gap: int = 3) -> dict:
    """Maps a sequence folder name to its partner of the other modality, or None. The Enterprise Dual writes the
    visual video as DJI_n and the thermal video as DJI_n+1 (sometimes the same n) with the same frame count, so a
    visual sequence v pairs with the thermal sequence v+1, else v, when their image counts differ by at most
    max_count_gap (checked against the released sample, which is exactly one such pair)."""
    partner = {}
    by_flight = defaultdict(list)
    for s in sequences:
        by_flight[s["flight"]].append(s)
    for flight, seqs in by_flight.items():
        vis = [s for s in seqs if s["modality"] == "rgb"]
        ir = {s["seq"]: s for s in seqs if s["modality"] == "thermal"}
        used = set()
        for v in sorted(vis, key=lambda s: s["seq"]):
            for cand in (v["seq"] + 1, v["seq"]):
                t = ir.get(cand)
                if t and t["folder"].name not in used and abs(len(t["images"]) - len(v["images"])) <= max_count_gap:
                    partner[v["folder"].name] = t["folder"].name
                    partner[t["folder"].name] = v["folder"].name
                    used.add(t["folder"].name)
                    break
    return partner


def parse_wisard(root: Path | None = None, max_images: int | None = None) -> list:
    """WiSARD v1: one folder per sequence ('<yymmdd>_<site>_<drone>_<IR|VIS>_<n>') of JPEG frames with YOLO labels
    (class 0 = human; frames without a label file are unlabelled video and are not indexed). Modality from the
    folder name. Group = the flight day (date, site, drone), so a visual sequence and its thermal partner never fall
    on different sides of a split. Pair id = flight, visual sequence number and frame index, shared by the visual
    and the thermal frame taken at the same instant (amendment 5). The full release is used when present, else the
    multi-modal sample (one paired flight)."""
    root = root or (config.DATASETS / "wisard")
    if (root / "WiSARDv1").is_dir():
        root = root / "WiSARDv1"
    elif (root / "WiSARD_sample").is_dir():
        root = root / "WiSARD_sample"
    seqs = wisard_sequences(root)
    partner = wisard_pairs(seqs)
    records = []
    for s in seqs:
        pair_seq = None
        if s["folder"].name in partner:
            pair_seq = s["seq"] if s["modality"] == "rgb" else next(t["seq"] for t in seqs if t["folder"].name == partner[s["folder"].name])
        for k, p in enumerate(s["images"]):
            label = p.with_suffix(".txt")
            if not label.exists():
                continue
            w, h = image_size(p)
            boxes = _yolo_boxes(label, w, h, person_classes={0})
            fi = _trailing_int(p.stem)
            fi = k if fi is None else fi
            pid = f"{s['flight']}:{pair_seq}:{fi}" if pair_seq is not None else None
            records.append(record("wisard", p, w, h, s["modality"], None, None, None, group=s["flight"], frame_index=fi,
                                  pair_id=pid, boxes=boxes, track_ids=None,
                                  meta={"sequence": s["folder"].name, "site": s["site"], "date": s["date"],
                                        "partner": partner.get(s["folder"].name)}))
            if max_images and len(records) >= max_images:
                return records
    return records


# -------------------------------------------------------------------------------------------------------- MOBDrone
def _clip_and_frame(file_name: str):
    stem = Path(file_name).stem
    m = re.match(r"^(.*?)[_\-\s]*(\d+)$", stem)
    if not m:
        return stem, None
    return m.group(1).rstrip("_- "), int(m.group(2))


def _altitude_from_name(*names):
    for n in names:
        m = re.search(r"(?<!\d)(\d{2,3})\s*m(?![a-z])", str(n).lower())
        if m:
            v = float(m.group(1))
            if 5 <= v <= 300:
                return v
    return None


def mobdrone_frame_plan(root: Path | None = None, stride: int | None = None) -> dict:
    """Reads the person annotation file and plans which frames to extract from which video.
    Returns {clip: {"video": path or None, "frames": {frame_index: file_name}}} plus counts."""
    root = root or (config.ARCHIVES / "mobdrone")
    stride = stride or config.MOBDRONE_FRAME_STRIDE
    ann = json.loads((root / "annotations_person_coco_classes.json").read_text())
    videos = [p for p in (root / "videos").rglob("*") if p.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv")]
    by_stem = {v.stem.lower(): v for v in videos}
    plan, unmatched = {}, Counter()
    images = sorted(ann["images"], key=lambda im: im["file_name"])
    per_clip_count = Counter()
    for im in images:
        clip, frame = _clip_and_frame(im["file_name"])
        per_clip_count[clip] += 1
        k = per_clip_count[clip] - 1
        if k % stride != 0:
            continue
        v = by_stem.get(clip.lower())
        if v is None:
            cands = [p for s, p in by_stem.items() if s in clip.lower() or clip.lower() in s]
            v = max(cands, key=lambda p: len(p.stem)) if cands else None
        if v is None:
            unmatched[clip] += 1
        entry = plan.setdefault(clip, {"video": str(v) if v else None, "frames": {}})
        entry["frames"][frame if frame is not None else k] = im["file_name"]
    return {"plan": plan, "unmatched_clips": dict(unmatched), "annotated_images": len(images), "videos": len(videos)}


def mobdrone_extract_frames(plan: dict, root: Path | None = None) -> dict:
    """Sequentially reads each video once and writes the planned frames as JPEGs under root/frames/<clip>/ (local)."""
    import cv2
    root = root or (config.DATASETS / "mobdrone")
    out_root = root / "frames"
    written, missing = 0, 0
    for clip, entry in plan["plan"].items():
        if entry["video"] is None:
            continue
        wanted = {int(k): v for k, v in entry["frames"].items()}
        out_dir = out_root / clip
        out_dir.mkdir(parents=True, exist_ok=True)
        todo = {k: Path(v).stem + ".jpg" for k, v in wanted.items() if not (out_dir / (Path(v).stem + ".jpg")).exists()}
        if not todo:
            continue
        cap = cv2.VideoCapture(entry["video"])
        idx, last = 0, max(todo)
        while idx <= last:
            ok, frame = cap.read()
            if not ok:
                break
            if idx in todo:                                 # JPEG at quality 92 whatever the annotation's extension says
                cv2.imwrite(str(out_dir / todo[idx]), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                written += 1
            idx += 1
        cap.release()
        missing += sum(1 for k in todo if k >= idx)
    return {"written": written, "missing_past_video_end": missing}


def mobdrone_materialise_frames(plan: dict, root: Path | None = None, archives: Path | None = None) -> dict:
    """Frames on the local disk for this session (amendment 4). The first session extracts them from the videos and
    stores one zip on Drive; every later session unpacks that zip instead of decoding 5.5 GB of video again."""
    import zipfile
    root = root or (config.DATASETS / "mobdrone")
    archives = archives or (config.ARCHIVES / "mobdrone")
    stride = config.MOBDRONE_FRAME_STRIDE
    cache = archives / f"frames_stride{stride}.zip"
    out_root = root / "frames"
    if cache.exists() and cache != root:
        from data_download import unzip
        unzip(cache, root)
        n = sum(1 for p in out_root.rglob("*") if p.suffix.lower() in IMG_EXT)
        return {"written": 0, "missing_past_video_end": 0, "from_cache": n, "cache": str(cache)}
    res = mobdrone_extract_frames(plan, root)
    if archives != root:
        tmp = cache.with_suffix(".zip.tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
            for p in sorted(q for q in out_root.rglob("*") if q.suffix.lower() in IMG_EXT):
                z.write(p, str(p.relative_to(root)))
        tmp.replace(cache)
        res["cache"] = str(cache)
    return res


def parse_mobdrone(root: Path | None = None, max_images: int | None = None, archives: Path | None = None) -> list:
    """Frames extracted from the videos (local), person boxes from the COCO file (Drive), altitude per clip from an
    annotation field when present, else from a '<n>m' token in the clip or video name."""
    root = root or (config.DATASETS / "mobdrone")
    archives = archives or (config.ARCHIVES / "mobdrone")
    ann = json.loads((archives / "annotations_person_coco_classes.json").read_text())
    cats = {c["id"]: c.get("name", "") for c in ann.get("categories", [])}
    person_cats = {cid for cid, n in cats.items() if is_person_name(n)}
    by_image = defaultdict(list)
    for a in ann.get("annotations", []):
        if a.get("category_id") in person_cats and a.get("bbox"):
            by_image[a["image_id"]].append(a["bbox"])
    frames = {Path(k).stem: v for k, v in _find_images(root / "frames").items()}   # frames are JPEG whatever the label file says
    records = []
    for im in ann["images"]:
        p = frames.get(Path(im["file_name"]).stem)
        if p is None:
            continue
        clip, frame = _clip_and_frame(im["file_name"])
        alt = _num(_meta_get(im, "altitude", "altitude_m", "flight_altitude", "alt", default=None))
        src = "frame" if alt is not None else None
        if alt is None:
            alt = _altitude_from_name(clip, im.get("file_name", ""), p.parent.name)
            src = "clip" if alt is not None else None
        boxes = [[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in by_image.get(im["id"], [])]
        w, h = im.get("width"), im.get("height")
        if not (w and h):
            w, h = image_size(p)
        records.append(record("mobdrone", p, w, h, "rgb", alt, src, None, group=clip, frame_index=frame, pair_id=None,
                              boxes=boxes, track_ids=None, meta={"file_name": im["file_name"]}))
        if max_images and len(records) >= max_images:
            break
    return records


# ------------------------------------------------------------------------------------------------------------- AFO
def parse_afo(root: Path | None = None, max_images: int | None = None) -> list:
    """Darknet layout: labels in PART_1/PART_1/6categories/<stem>.txt, images across PART_*/PART_*/images/, class
    names in 6categories.names; the person class is the one whose name contains a person word. Split files give the
    published train, validation and test membership; group is the leading token of the file name."""
    root = root or (config.DATASETS / "afo")
    names_file = next(iter(root.rglob("6categories.names")), None)
    if names_file is None:
        return []
    names = [n.strip() for n in names_file.read_text().splitlines() if n.strip()]
    person_classes = {i for i, n in enumerate(names) if is_person_name(n)}
    label_dir = names_file.parent / "6categories"
    splits = {}
    for s in ("train", "validation", "test"):
        f = names_file.parent / f"{s}.txt"
        if f.exists():
            for line in f.read_text().splitlines():
                if line.strip():
                    splits[Path(line.strip()).name] = s
    images = _find_images(root)
    records = []
    for fname, p in sorted(images.items()):
        label = label_dir / (Path(fname).stem + ".txt")
        if not label.exists():
            continue
        w, h = image_size(p)
        boxes = _yolo_boxes(label, w, h, person_classes)
        group = re.split(r"[_\-\s]", Path(fname).stem)[0]
        records.append(record("afo", p, w, h, "rgb", None, None, None, group=group, frame_index=_trailing_int(Path(fname).stem),
                              pair_id=None, boxes=boxes, track_ids=None, meta={"afo_split": splits.get(fname), "classes": names}))
        if max_images and len(records) >= max_images:
            break
    return records


PARSERS = {"seadronessee": parse_seadronessee, "wisard": parse_wisard, "mobdrone": parse_mobdrone, "afo": parse_afo}


# ------------------------------------------------------------------------------------------- splits by group
_CLIP_SUFFIX = re.compile(r"^(?P<base>.+?)(?:[_\-\s]*(?:clip|part|seg|c|p)?[_\-\s]*\d{1,3})$", re.IGNORECASE)


def video_group(record: dict) -> str:
    """Split unit: the video, flight or clip family a frame comes from (amendment 2.11).
    MOBDrone clips cut from one video share a name stem; the trailing clip number is dropped."""
    ds, g = record["dataset"], record["group"]
    if ds == "mobdrone":
        m = _CLIP_SUFFIX.match(g)
        return f"{ds}:{m.group('base') if m else g}"
    return f"{ds}:{g}"


SMALL_STRATUM = 6                                 # strata with fewer groups are dealt by size, not drawn at random


def group_stratum(records: list) -> tuple:
    """What kind of group this is: which cameras it holds and whether it holds synchronised pairs (amendment 11)."""
    return (tuple(sorted({r["modality"] for r in records})), any(r.get("pair_id") for r in records))


def assign_splits(index: dict, fractions: dict | None = None, seed: int | None = None) -> dict:
    """Group -> split, drawn per dataset and per stratum (camera set, paired or not), so every split holds groups of
    every kind that has at least three groups: in particular every split holds a flight with synchronised visual and
    thermal pairs (amendment 11). The same function serves notebook 01 (the detectors train on the development
    groups only, amendment 10) and notebook 02 (the pools)."""
    import random
    from collections import defaultdict
    fractions = fractions or config.SPLIT_FRACTIONS
    rng = random.Random(config.NS_FIXTURE if seed is None else seed)
    out = {}
    for ds, recs in sorted(index.items()):
        by_group = defaultdict(list)
        for r in recs:
            by_group[video_group(r)].append(r)
        strata = defaultdict(list)
        for g, rs in sorted(by_group.items()):
            strata[group_stratum(rs)].append(g)
        for key in sorted(strata):
            groups = sorted(strata[key])
            n = len(groups)
            if n < SMALL_STRATUM:
                # few groups of this kind: deal them by size, largest first, development, calibration, test, development,
                # ... so that the development split, which fits the tables, holds the most frames of the kind
                groups.sort(key=lambda g: (-len(by_group[g]), g))
                order = ("development", "calibration", "test") if n >= 3 else ("development", "test")
                for i, g in enumerate(groups):
                    out[g] = order[i % len(order)]
                continue
            rng.shuffle(groups)
            n_dev = int(round(n * fractions["development"]))
            n_cal = int(round(n * fractions["calibration"]))
            n_dev, n_cal = max(1, n_dev), max(1, n_cal)  # every split gets at least one group of this kind
            while n_dev + n_cal >= n:
                if n_cal > 1:
                    n_cal -= 1
                else:
                    n_dev -= 1
            for i, g in enumerate(groups):
                out[g] = "development" if i < n_dev else ("calibration" if i < n_dev + n_cal else "test")
    return out
