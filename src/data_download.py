"""Dataset acquisition. Every fetch is idempotent and resumable, returns a status dict and never raises, so a session
that loses a download retries it next time and the other datasets still proceed.

Archives persist under config.ARCHIVES (Drive, outside the repository) and are unpacked into config.DATASETS on the
local disk at the start of every session that needs images (amendment 4; in fixture mode both are the same folder):
  seadronessee/  Object Detection v2 (compressed JPEG version) from the authors' public Nextcloud share, in chunks
  mobdrone/      MOBDrone_videos.zip (unpacked on Drive: 66 large files) and annotations_person_coco_classes.json (CC BY 4.0)
  wisard/        WiSARDv1.zip, a server-side Drive copy of the authors' file (the public link is quota limited)
  afo/           jgasienica/afo-dataset from Hugging Face (CC BY-NC-SA 3.0), with a token only
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import config

ZENODO_MOBDRONE = "https://zenodo.org/records/5996890/files/"
MOBDRONE_FILES = ("MOBDrone_videos.zip", "annotations_person_coco_classes.json", "README.pdf")
WISARD_GDRIVE_ID = "1PKjGCqUszHH1nMbXUBTwPSDqRabAt_ht"          # WiSARDv1, about 40.5 GB
WISARD_SAMPLE_GDRIVE_ID = "1uSgMXuZGVCrWM_151UcykyHejxxaVHOo"   # multi-modal sample, about 1 GB
AFO_HF_REPO = "jgasienica/afo-dataset"


def _log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _tool(name):
    return shutil.which(name)


def _apt_install(pkg: str) -> bool:
    try:
        r = subprocess.run(["apt-get", "install", "-y", "-q", pkg], capture_output=True, text=True, timeout=600)
        return r.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def http_download(url: str, dest: Path, chunk_mb: int = 8, attempts: int = 12) -> Path:
    """Resumable download with retries. Prefers aria2c (several connections, resumes), then wget -c, then a Python
    loop with Range requests. Zenodo in particular stalls and drops connections, so every route resumes from the
    bytes already on disk and tries again."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    if not _tool("aria2c"):
        _apt_install("aria2")
    if _tool("aria2c"):
        for attempt in range(attempts):
            r = subprocess.run(["aria2c", "-c", "-x", "8", "-s", "8", "-k", "4M", "--file-allocation=none", "--retry-wait=10",
                                "--max-tries=5", "--timeout=120", "--console-log-level=warn", "--summary-interval=60",
                                "-d", str(dest.parent), "-o", part.name, url], capture_output=True, text=True)
            if r.returncode == 0 and part.exists():
                part.replace(dest)
                return dest
            _log(f"  aria2c attempt {attempt + 1} failed (rc {r.returncode}): {(r.stderr or r.stdout)[-300:]}")
            time.sleep(15)
    if _tool("wget"):
        for attempt in range(attempts):
            r = subprocess.run(["wget", "-c", "-q", "--tries=5", "--timeout=120", "--waitretry=10", "-O", str(part), url],
                               capture_output=True, text=True)
            if r.returncode == 0 and part.exists():
                part.replace(dest)
                return dest
            _log(f"  wget attempt {attempt + 1} failed (rc {r.returncode}): {r.stderr[-300:]}")
            time.sleep(15)
    import urllib.request
    last = None
    for attempt in range(attempts):
        try:
            have = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(url, headers={"User-Agent": "sweepbound/1.0", **({"Range": f"bytes={have}-"} if have else {})})
            with urllib.request.urlopen(req, timeout=120) as r:
                status = getattr(r, "status", 200)
                if have and status != 206:
                    have = 0
                total = r.headers.get("Content-Length")
                with open(part, "ab" if have else "wb") as f:
                    got = 0
                    while True:
                        b = r.read(chunk_mb * 1024 * 1024)
                        if not b:
                            break
                        f.write(b); got += len(b)
                if total is not None and got < int(total):
                    raise IOError(f"short read: {got} of {total} bytes")
            part.replace(dest)
            return dest
        except Exception as e:  # noqa: BLE001
            last = e
            _log(f"  python download attempt {attempt + 1} failed: {repr(e)[:200]}")
            time.sleep(15)
    raise IOError(f"download failed after {attempts} attempts: {last!r}")


def unzip(archive: Path, target: Path, marker_name: str = "extracted.json") -> Path:
    """Extracts once; a marker inside target records the archive name and entry count."""
    marker = target / marker_name
    if marker.exists() and json.loads(marker.read_text()).get("archive") == archive.name:
        return target
    target.mkdir(parents=True, exist_ok=True)
    if shutil.which("unzip"):
        r = subprocess.run(["unzip", "-n", "-q", str(archive), "-d", str(target)], capture_output=True, text=True)
        if r.returncode not in (0, 1):                   # 1 = warnings only
            raise IOError(r.stderr[-500:])
        with zipfile.ZipFile(archive) as z:
            n = len(z.namelist())
    else:
        with zipfile.ZipFile(archive) as z:
            z.extractall(target)
            n = len(z.namelist())
    marker.write_text(json.dumps({"archive": archive.name, "entries": n}))
    return target


def _status(dataset: str, status: str, detail: str = "", **extra) -> dict:
    return {"dataset": dataset, "status": status, "detail": detail, **extra}


# ----------------------------------------------------------------------------------------------------- SeaDronesSee
# Object Detection v2 is served from the authors' public Nextcloud share (the compressed, JPEG version; CC0), the same
# share the maite-datasets loader uses. The benchmark site itself is often unreachable. Train and val carry labels;
# the test split has no ground truth and is not fetched.
SDS_SHARE_TOKEN = "ZZxX65FGnQ8zjBP"
SDS_DAV = f"https://cloud.cs.uni-tuebingen.de/public.php/dav/files/{SDS_SHARE_TOKEN}/"
SDS_SPLITS = ("train", "val")
SDS_CHUNK = 400                                           # images per generated zip; the share streams zips without resume


def _dav_list(folder_url: str, token: str = SDS_SHARE_TOKEN, attempts: int = 6) -> list:
    """File names in a Nextcloud public-share folder (WebDAV PROPFIND, depth 1, share token as user name)."""
    import urllib.request, urllib.parse, base64, xml.etree.ElementTree as ET
    last = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(folder_url, method="PROPFIND", headers={
                "Depth": "1", "Authorization": "Basic " + base64.b64encode(f"{token}:".encode()).decode(),
                "User-Agent": "sweepbound/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                body = r.read()
            names = []
            for href in ET.fromstring(body).iter("{DAV:}href"):
                name = urllib.parse.unquote(href.text.rstrip("/").rsplit("/", 1)[-1])
                if name.lower().endswith((".jpg", ".jpeg", ".png")):
                    names.append(name)
            return sorted(set(names), key=lambda n: (len(n), n))
        except Exception as e:  # noqa: BLE001
            last = e
            _log(f"  PROPFIND attempt {attempt + 1} failed: {repr(e)[:200]}")
            time.sleep(15)
    raise IOError(f"could not list {folder_url}: {last!r}")


def _dav_zip_url(folder_url: str, names: list) -> str:
    import urllib.parse
    return folder_url + "?accept=zip&files=" + urllib.parse.quote(json.dumps(names, separators=(",", ":")))


def reachable(url: str, timeout: int = 20, attempts: int = 2) -> bool:
    """True when the host answers an HTTP request at all (any status). The Tübingen hosts were unreachable for a
    whole day on 23 December 2026; without this probe the retrying downloaders spend an hour on a dead host."""
    import urllib.request, urllib.error
    for _ in range(attempts):
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "sweepbound/1.0"})
            urllib.request.urlopen(req, timeout=timeout)
            return True
        except urllib.error.HTTPError:
            return True                                   # answered, even if with an error status
        except Exception:  # noqa: BLE001
            time.sleep(5)
    return False


def stream_download(url: str, dest: Path, attempts: int = 8, chunk_mb: int = 8) -> Path:
    """Plain streamed download for server-generated zips (no Content-Length, no Range): each attempt restarts."""
    import urllib.request
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    last = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "sweepbound/1.0"})
            with urllib.request.urlopen(req, timeout=180) as r, open(part, "wb") as f:
                while True:
                    b = r.read(chunk_mb * 1024 * 1024)
                    if not b:
                        break
                    f.write(b)
            with zipfile.ZipFile(part) as z:                  # a truncated stream fails here and is retried
                z.testzip()
            part.replace(dest)
            return dest
        except Exception as e:  # noqa: BLE001
            last = e
            _log(f"  stream attempt {attempt + 1} failed: {repr(e)[:200]}")
            time.sleep(20)
    raise IOError(f"download failed after {attempts} attempts: {last!r}")


def fetch_seadronessee(root: Path | None = None, archives: Path | None = None, splits=SDS_SPLITS) -> dict:
    """Annotations and images of Object Detection v2 from the public share into archives/ (Drive), unpacked to the
    local root. Archives dropped in by hand (any other *.zip in archives/) are unpacked as well. Status is 'ready'
    when at least one annotation JSON is present after unpacking."""
    root = root or (config.DATASETS / "seadronessee")
    archives = archives or (config.ARCHIVES / "seadronessee")
    root.mkdir(parents=True, exist_ok=True); archives.mkdir(parents=True, exist_ok=True)
    try:
        try:
            if config.FIXTURE:
                raise RuntimeError("fixture mode: no network")
            need = [sp for sp in splits if not (archives / "annotations" / f"instances_{sp}.json").exists()
                    or not (archives / f"listing_{sp}.json").exists()]
            if need and not reachable(SDS_DAV):
                raise IOError("share host unreachable (probe timed out)")
            for split in splits:
                http_download(SDS_DAV + f"Compressed%20Version/annotations/instances_{split}.json",
                              archives / "annotations" / f"instances_{split}.json")
            for split in splits:
                folder = SDS_DAV + f"Compressed%20Version/images/{split}/"
                listing = archives / f"listing_{split}.json"
                if listing.exists():
                    names = json.loads(listing.read_text())
                else:
                    names = _dav_list(folder)
                    listing.write_text(json.dumps(names))
                chunks = [names[i:i + SDS_CHUNK] for i in range(0, len(names), SDS_CHUNK)]
                _log(f"seadronessee {split}: {len(names)} images in {len(chunks)} archives")
                for k, chunk in enumerate(chunks, 1):
                    stream_download(_dav_zip_url(folder, chunk), archives / f"images_{split}_{k:02d}.zip")
        except Exception as e:  # noqa: BLE001
            _log("SeaDronesSee share fetch incomplete:", repr(e)[:200])
        for z in sorted(archives.glob("images_*_*.zip")):
            split = z.stem.split("_")[1]
            unzip(z, root / "images" / split, marker_name=f"{z.stem}.extracted.json")
        for z in sorted(p for p in archives.glob("*.zip") if not p.name.startswith("images_")):
            unzip(z, root / z.stem)
        ann_dir = root / "annotations"; ann_dir.mkdir(exist_ok=True)
        for j in (archives / "annotations").glob("*.json") if (archives / "annotations").exists() else []:
            if not (ann_dir / j.name).exists():
                shutil.copy(j, ann_dir / j.name)
        jsons = [p for p in root.rglob("*.json") if "instances" in p.name.lower() or "annotations" in p.parent.name.lower()]
        images = sum(1 for _ in (root / "images").rglob("*.jpg")) if (root / "images").exists() else 0
        if jsons:
            return _status("seadronessee", "ready", f"{len(jsons)} annotation files, {images} images",
                           files=[str(p.relative_to(root)) for p in jsons], images=images)
        return _status("seadronessee", "missing", "no annotations fetched or found; the share may be down, retry next session")
    except Exception as e:  # noqa: BLE001
        return _status("seadronessee", "failed", repr(e)[:300])


# --------------------------------------------------------------------------------------------------------- MOBDrone
def fetch_mobdrone(root: Path | None = None) -> dict:
    """The videos and the annotation file stay on Drive (66 large files read sequentially); frames are extracted to
    the local disk by data_index.mobdrone_materialise_frames and cached as one zip on Drive."""
    root = root or (config.ARCHIVES / "mobdrone")
    root.mkdir(parents=True, exist_ok=True)
    try:
        for name in MOBDRONE_FILES:
            dest = root / name
            if not dest.exists():
                _log("downloading", name)
                http_download(ZENODO_MOBDRONE + name + "?download=1", dest)
        unzip(root / "MOBDrone_videos.zip", root / "videos")
        videos = [p for p in (root / "videos").rglob("*") if p.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv")]
        if not videos:
            return _status("mobdrone", "failed", "archive unpacked but no video files found")
        return _status("mobdrone", "ready", f"{len(videos)} videos", videos=len(videos))
    except Exception as e:  # noqa: BLE001
        return _status("mobdrone", "failed", repr(e)[:300])


# ----------------------------------------------------------------------------------------------------------- WiSARD
def _gdrive_zip(archives: Path, root: Path, file_id: str, name: str) -> Path | None:
    """The archive in archives/ (kept; fetched with gdown when absent), unpacked into root/<stem>/."""
    import gdown
    dest = archives / name
    if not dest.exists():
        _log("downloading", dest.name, "from Google Drive")
        out = gdown.download(id=file_id, output=str(dest), quiet=False, resume=True)
        if out is None or not dest.exists():
            return None
    unzip(dest, root / dest.stem)
    return root / dest.stem


def fetch_wisard(root: Path | None = None, sample_only: bool = False, archives: Path | None = None) -> dict:
    """WiSARDv1.zip in datasets/wisard/ on Drive is a server-side copy of the authors' 43.5 GB file (the public link
    refuses anonymous downloads once its daily quota is used). When it is absent the full file is tried through the
    link and then the 1 GB multi-modal sample (amendment 2.12); status 'sample' says which one the index is built from."""
    root = root or (config.DATASETS / "wisard")
    archives = archives or (config.ARCHIVES / "wisard")
    root.mkdir(parents=True, exist_ok=True); archives.mkdir(parents=True, exist_ok=True)
    try:
        got, status = None, "ready"
        if not sample_only:
            try:
                got = _gdrive_zip(archives, root, WISARD_GDRIVE_ID, "WiSARDv1.zip")
            except Exception as e:  # noqa: BLE001
                _log("full WiSARD download failed:", repr(e)[:200])
                got = None
        if got is None:
            got = _gdrive_zip(archives, root, WISARD_SAMPLE_GDRIVE_ID, "WiSARD_sample.zip")
            status = "sample"
        if got is None:
            return _status("wisard", "failed", "neither the full file nor the sample could be fetched (quota or permission); retry next session")
        labels = list(got.rglob("*.txt"))
        yamls = list(got.rglob("*.yaml")) + list(got.rglob("*.yml"))
        return _status("wisard", status, f"{got.name}: {len(labels)} label files, {len(yamls)} metadata files",
                       labels=len(labels), yamls=len(yamls), source=got.name)
    except Exception as e:  # noqa: BLE001
        return _status("wisard", "failed", repr(e)[:300])


# -------------------------------------------------------------------------------------------------------------- AFO
def hf_token():
    """A Hugging Face token from the environment or the Colab secret HF_TOKEN; None when absent."""
    import os
    t = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if not t:
        try:
            from google.colab import userdata
            t = userdata.get("HF_TOKEN")
        except Exception:  # noqa: BLE001
            t = None
    return t or None


def fetch_afo(root: Path | None = None) -> dict:
    """AFO is about 14,000 small files on Hugging Face; anonymous downloads are rate limited (amendment 3), so the
    fetch runs only with a token and is otherwise recorded as deferred. AFO is a shift set only."""
    root = root or (config.DATASETS / "afo")
    root.mkdir(parents=True, exist_ok=True)
    token = hf_token()
    if not token:
        return _status("afo", "deferred", "no Hugging Face token (Colab secret HF_TOKEN); anonymous downloads of about 14,000 files are rate limited")
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=AFO_HF_REPO, repo_type="dataset", local_dir=str(root), max_workers=4, token=token)
        images = [p for p in root.rglob("*.jpg")]
        names = list(root.rglob("6categories.names"))
        if not images or not names:
            return _status("afo", "failed", f"{len(images)} images, {len(names)} names files after download")
        return _status("afo", "ready", f"{len(images)} images", images=len(images))
    except Exception as e:  # noqa: BLE001
        return _status("afo", "failed", repr(e)[:300])


FETCHERS = {"seadronessee": fetch_seadronessee, "mobdrone": fetch_mobdrone, "wisard": fetch_wisard, "afo": fetch_afo}


def fetch_all(names=("seadronessee", "mobdrone", "wisard", "afo")) -> dict:
    out = {}
    for n in names:
        _log("fetch", n)
        out[n] = FETCHERS[n]()
        _log(" ", out[n]["status"], out[n]["detail"])
    return out
