#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
az_asr_data.py

Collects every open Azerbaijani speech dataset into one clean, combined dataset.

Three steps:
  1. download : pulls the raw files from Hugging Face and other sites
  2. prepare  : converts all audio to 16 kHz mono FLAC, one manifest per source
  3. combine  : cleans text, removes duplicates and test leaks, builds final splits

Examples:
  python az_asr_data.py list
  python az_asr_data.py all --root D:/AZ_ASR_DATA
  python az_asr_data.py download --only fleurs yodas
  python az_asr_data.py prepare --workers 6
  python az_asr_data.py combine
"""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import unicodedata
import zipfile
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

TARGET_SR = 16000
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".webm", ".aac"}

# ---------------------------------------------------------------------------
# Source registry
# priority: lower number wins when the same clip appears in two sources
# commercial: True only when the licence clearly allows selling a product
# ---------------------------------------------------------------------------
SOURCES = {
    "fleurs": dict(
        kind="fleurs", repo="google/fleurs", patterns=["az_az"],
        license="CC-BY-4.0", commercial=True, priority=1, hours="~14 h read",
        note="Standard benchmark. Its test split is never used for training."),
    "common_voice": dict(
        kind="common_voice", manual=True,
        license="CC0-1.0", commercial=True, priority=2, hours="~1.6 h read",
        note="Manual download from Mozilla Data Collective (see README)."),
    "worldspeech": dict(
        kind="hf", repo="disco-eth/WorldSpeech", patterns=["az_az"],
        license="CC-BY-NC-4.0", commercial=False, priority=3, hours="~305 h broadcast",
        note="Non commercial. Source audio is VOA public domain, can be rebuilt later."),
    "localdoc": dict(
        kind="hf", repo="LocalDoc/azerbaijani_asr", patterns=None,
        license="CC-BY-4.0 (origin undocumented)", commercial=False, priority=4,
        hours="~328 h mixed", note="Origin unknown, treat as research only."),
    "yodas": dict(
        kind="yodas", repo="espnet/yodas", patterns=["data/az000/", "data/az100/"],
        license="CC-BY-3.0", commercial=True, priority=5, hours="~4 h YouTube",
        note="Uploader captions, not always human checked."),
    "azspeech_preview": dict(
        kind="hf", repo="interneuronai/azspeech", patterns=None,
        license="Apache-2.0 preview (full set gated)", commercial=False, priority=6,
        hours="small preview", note="Apply for the ~400 h academic set separately."),
    "audiobooks": dict(
        kind="hf", repo="asmarhajizada/azerbaijani-audiobooks", patterns=None,
        license="none declared", commercial=False, priority=6, hours="~27 h read",
        note="No licence. Research only."),
    "south_az": dict(
        kind="hf", repo="yoyo-research-group/south-azerbaijani-asr", patterns=None,
        license="CC-BY-4.0 (speakers may be synthetic)", commercial=False, priority=8,
        hours="~17 h read", script="azb",
        note="South Azerbaijani (Arabic script). Kept in its own pool."),
    "voxlingua": dict(
        kind="voxlingua", url="https://bark.phon.ioc.ee/voxlingua107/az.zip",
        license="CC-BY-4.0", commercial=True, priority=9, hours="~58 h YouTube",
        labeled=False, note="No transcripts. Kept for self training later."),
}

NOT_OPEN = [
    ("CMU Wilderness AZEBSA", "~8 h Bible readings, audio restricted", "Festvox / CMU"),
    ("Emergency call centre corpus", "80 h real 112 phone calls, never released",
     "ATL Tech + ADA University + AzTU (ask about a research partnership)"),
    ("Kartal-Ol AZB Gold Testset", "South Azerbaijani benchmark, audio not released", "Kartalol"),
    ("interneuronai/azspeech full", "~400 h free for academics under agreement",
     "Alas Development Center, Baku"),
    ("AZ-SRDat", "speaker recognition only, never released", "Institute of IT, ANAS"),
]

TEXT_COLS = ["human_transcript", "raw_transcription", "transcription", "transcript",
             "sentence", "text", "normalized_text", "normalized", "label"]
SPK_COLS = ["speaker_id", "speaker", "client_id", "spk_id", "spk"]
GENDER_COLS = ["gender", "sex"]
ID_COLS = ["id", "utt_id", "audio_id", "segment_id", "uid", "key"]
FILE_COLS = ["file_name", "audio_filepath", "filepath", "file", "filename", "path", "wav", "audio"]

BLOCKING_FLAGS = {"empty_text", "too_short", "too_long", "bad_speech_rate",
                  "has_cyrillic", "has_arabic", "leak_eval_text", "eval_speaker", "duplicate"}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def log(msg):
    print(msg, flush=True)


def raw_dir(root, name):
    return root / "raw" / name


def proc_dir(root, name):
    return root / "processed" / name


def safe_id(s):
    return re.sub(r"[^A-Za-z0-9_\-]", "_", str(s))[:150]


def short_hash(s, n=12):
    return hashlib.sha1(str(s).encode("utf-8")).hexdigest()[:n] if s else ""


def pick(names, candidates):
    lower = {n.lower(): n for n in names}
    for c in candidates:
        if c in lower:
            return lower[c]
    return None


def split_from_path(p):
    s = str(p).lower().replace("\\", "/")
    if re.search(r"(^|[/_.\-])test([/_.\-]|$)", s):
        return "test"
    if re.search(r"(^|[/_.\-])(dev|valid|validation|val)([/_.\-]|$)", s):
        return "dev"
    return "train"


def check_disk(root, need_gb=250):
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free / 1e9
    log(f"Free space at {root}: {free:.0f} GB")
    if free < need_gb:
        log(f"  Warning: the full set needs about {need_gb} GB. Use --only to pick sources, "
            f"or point --root to a bigger drive.")


def read_tsv(path):
    if not path.exists():
        return []
    fh = open_text(path)
    if fh is None:
        return []
    with fh:
        return list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))


def open_text(path):
    """Opens a text file, trying a few encodings before giving up."""
    for enc in ("utf-8-sig", "utf-8", "cp1256", "cp1254", "cp1251", "latin-1"):
        try:
            fh = open(path, encoding=enc, newline="")
            fh.read(4096)
            fh.seek(0)
            return fh
        except (UnicodeDecodeError, LookupError):
            try:
                fh.close()
            except Exception:
                pass
    return None


def read_table(path):
    """Yields dict rows from csv, tsv or jsonl files."""
    fh = open_text(path)
    if fh is None:
        log(f"  Skipping {path.name}: cannot read its text encoding")
        return
    suf = path.suffix.lower()
    try:
        if suf == ".jsonl":
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
        else:
            delim = "\t" if suf == ".tsv" else ","
            yield from csv.DictReader(fh, delimiter=delim)
    except (UnicodeDecodeError, csv.Error) as e:
        log(f"  Stopped reading {path.name}: {type(e).__name__}")
    finally:
        fh.close()


def safe_extract(archive, dest):
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / (archive.name + ".extracted")
    if marker.exists():
        return
    log(f"  Extracting {archive.name} ...")
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest)
    else:
        with tarfile.open(archive) as tf:
            try:
                tf.extractall(dest, filter="data")
            except TypeError:
                tf.extractall(dest)
    marker.touch()


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def hf_download(repo, dest, patterns=None):
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    page = f"https://huggingface.co/datasets/{repo}"
    try:
        files = HfApi().list_repo_files(repo, repo_type="dataset")
    except GatedRepoError:
        log(f"  [gated] Open {page}, accept the terms, run 'hf auth login', then retry.")
        return False
    except RepositoryNotFoundError:
        log(f"  [not found] {repo} may be private, renamed or removed.")
        return False
    except (HfHubHTTPError, Exception) as e:
        log(f"  [error] {repo}: {type(e).__name__}: {e}")
        return False

    chosen = [f for f in files if not patterns or any(p in f for p in patterns)]
    chosen += [f for f in files if Path(f).name.lower().startswith(("readme", "license"))]
    chosen = sorted(set(chosen))
    if not chosen:
        log(f"  [empty] No matching files in {repo} for {patterns}.")
        return False
    log(f"  {len(chosen)} files to fetch (resumes automatically if interrupted)")
    try:
        snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(dest),
                          allow_patterns=chosen, max_workers=8)
    except GatedRepoError:
        log(f"  [gated] Open {page}, accept the terms, run 'hf auth login', then retry.")
        return False
    except (HfHubHTTPError, Exception) as e:
        log(f"  [error] {repo}: {type(e).__name__}: {e}. Run the command again to resume.")
        return False
    return True


def url_download(url, out):
    import requests
    from tqdm import tqdm

    out.parent.mkdir(parents=True, exist_ok=True)
    ok_marker = out.with_name(out.name + ".ok")
    if ok_marker.exists():
        log("  Already downloaded.")
        return True
    part = out.with_name(out.name + ".part")
    pos = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={pos}-"} if pos else {}
    try:
        with requests.get(url, stream=True, headers=headers, timeout=60) as r:
            if r.status_code == 416:
                pass
            elif r.status_code not in (200, 206):
                log(f"  [error] {url} returned HTTP {r.status_code}")
                return False
            else:
                resume = r.status_code == 206
                total = int(r.headers.get("Content-Length", 0)) + (pos if resume else 0)
                with open(part, "ab" if resume else "wb") as fh, tqdm(
                        total=total or None, initial=pos if resume else 0,
                        unit="B", unit_scale=True, desc=out.name) as bar:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
                        bar.update(len(chunk))
    except Exception as e:
        log(f"  [error] {e}. Run the command again to resume.")
        return False
    part.replace(out)
    ok_marker.touch()
    return True


def download_source(root, name):
    cfg = SOURCES[name]
    dest = raw_dir(root, name)
    log(f"\n=== Download: {name} ===")
    if cfg["kind"] == "common_voice":
        dest.mkdir(parents=True, exist_ok=True)
        found = list(dest.glob("*.tar*")) + list(dest.glob("*.tgz")) + list(dest.rglob("validated.tsv"))
        if found:
            log("  Common Voice files found.")
        else:
            log("  Manual step: sign in at https://mozilladatacollective.com, accept the "
                "Common Voice terms, download the Azerbaijani (az) archive, and put it in:")
            log(f"  {dest}")
        return
    if cfg["kind"] == "voxlingua":
        url_download(cfg["url"], dest / "az.zip")
        return
    hf_download(cfg["repo"], dest, cfg.get("patterns"))


# ---------------------------------------------------------------------------
# Audio worker (runs in separate processes)
# ---------------------------------------------------------------------------
def _ffmpeg_decode(data, path):
    import numpy as np
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error",
           "-i", "pipe:0" if data is not None else str(path),
           "-ac", "1", "-ar", str(TARGET_SR), "-f", "f32le", "pipe:1"]
    p = subprocess.run(cmd, input=data, capture_output=True, check=True)
    return np.frombuffer(p.stdout, dtype=np.float32)


def decode_audio(data=None, path=None):
    import numpy as np
    import soundfile as sf
    import soxr
    try:
        src = io.BytesIO(data) if data is not None else str(path)
        wav, sr = sf.read(src, dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        if sr != TARGET_SR:
            wav = soxr.resample(wav, sr, TARGET_SR)
    except Exception:
        wav = _ffmpeg_decode(data, path)
    return np.clip(wav, -1.0, 1.0).astype("float32")


def process_item(job):
    import soundfile as sf
    out = Path(job["out"])
    meta = job["meta"]
    try:
        if out.exists() and out.stat().st_size > 0:
            dur = sf.info(str(out)).duration
        else:
            wav = decode_audio(job.get("data"), job.get("src"))
            if wav.size == 0:
                return None, f"{meta['id']}: empty audio"
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.stem + ".tmp.flac")
            sf.write(str(tmp), wav, TARGET_SR, format="FLAC", subtype="PCM_16")
            os.replace(tmp, out)
            dur = len(wav) / TARGET_SR
        rec = dict(meta)
        rec["duration"] = round(float(dur), 3)
        return rec, None
    except Exception as e:
        return None, f"{meta['id']}: {type(e).__name__}: {e}"


class SourceWriter:
    """Sends audio jobs to worker processes and writes the source manifest."""

    def __init__(self, root, name, workers):
        from tqdm import tqdm
        self.root, self.name, self.cfg = root, name, SOURCES[name]
        self.dir = proc_dir(root, name)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.part = self.dir / "manifest.jsonl.part"
        self.manifest = open(self.part, "w", encoding="utf-8")
        self.errlog = open(self.dir / "errors.log", "w", encoding="utf-8")
        self.pool = ProcessPoolExecutor(max_workers=workers)
        self.pending = deque()
        self.seen = set()
        self.ok = self.err = 0
        self.bar = tqdm(desc=name, unit="clip")

    def add(self, uid, text, orig_split, data=None, src=None, speaker="", gender="",
            extra=None, labeled=True):
        uid = safe_id(f"{self.name}_{uid}")
        base, n = uid, 1
        while uid in self.seen:
            n += 1
            uid = f"{base}_{n}"
        self.seen.add(uid)
        out = self.dir / "audio" / short_hash(uid, 2) / f"{uid}.flac"
        clean_extra = {}
        for k, v in (extra or {}).items():
            if isinstance(v, (int, float, bool)) or v is None:
                clean_extra[k] = v
            else:
                clean_extra[k] = str(v)[:300]
        meta = dict(
            id=uid, source=self.name,
            audio=out.relative_to(self.root).as_posix(),
            text_raw="" if text is None else str(text),
            orig_split=orig_split, speaker=str(speaker or ""), gender=str(gender or ""),
            license=self.cfg["license"], commercial_ok=self.cfg["commercial"],
            script=self.cfg.get("script", "azj"),
            labeled=bool(labeled and self.cfg.get("labeled", True)),
            extra=clean_extra)
        job = dict(out=str(out), data=data, src=str(src) if src else None, meta=meta)
        self.pending.append(self.pool.submit(process_item, job))
        if len(self.pending) >= 512:
            self._drain(256)

    def _drain(self, keep):
        while len(self.pending) > keep:
            rec, err = self.pending.popleft().result()
            if rec:
                self.manifest.write(json.dumps(rec, ensure_ascii=False) + "\n")
                self.ok += 1
            else:
                self.errlog.write(err + "\n")
                self.err += 1
            self.bar.update(1)

    def close(self):
        self._drain(0)
        self.pool.shutdown()
        self.bar.close()
        self.manifest.close()
        self.errlog.close()
        os.replace(self.part, self.dir / "manifest.jsonl")
        (self.dir / ".done").touch()
        log(f"  {self.name}: {self.ok} clips ready, {self.err} failed (see errors.log)")


# ---------------------------------------------------------------------------
# Readers for each data layout
# ---------------------------------------------------------------------------
def add_from_parquet(w, files, base):
    import pyarrow as pa
    import pyarrow.parquet as pq

    for f in files:
        pf = pq.ParquetFile(str(f))
        schema = pf.schema_arrow
        names = schema.names
        audio_col = None
        for fld in schema:
            if pa.types.is_struct(fld.type) and any(s.name == "bytes" for s in fld.type):
                audio_col = fld.name
                break
        if audio_col is None and "audio" in names:
            audio_col = "audio"
        path_col = pick(names, FILE_COLS) if audio_col is None else None
        if audio_col is None and path_col is None:
            log(f"  Skipping {f.name}: no audio column (columns: {names})")
            continue
        if audio_col is None:
            log(f"  {f.name}: audio comes from paths in '{path_col}'")
        text_col = pick(names, TEXT_COLS)
        spk_col, gen_col, id_col = pick(names, SPK_COLS), pick(names, GENDER_COLS), pick(names, ID_COLS)
        split_col = pick(names, ["split"])
        used = {audio_col, text_col, spk_col, gen_col, id_col, split_col}
        extra_cols = [fld.name for fld in schema if fld.name not in used and (
            pa.types.is_integer(fld.type) or pa.types.is_floating(fld.type)
            or pa.types.is_boolean(fld.type) or pa.types.is_string(fld.type)
            or pa.types.is_large_string(fld.type))]
        missing = 0
        rel = f.relative_to(base).as_posix()
        split = split_from_path(rel)
        log(f"  {rel}: audio='{audio_col}' text='{text_col}' speaker='{spk_col}'")
        if text_col is None:
            log("    Warning: no text column found, clips will be marked unlabeled.")
        for bi, batch in enumerate(pf.iter_batches(batch_size=64)):
            d = batch.to_pydict()
            for i in range(batch.num_rows):
                data = src = None
                if audio_col:
                    a = d[audio_col][i]
                    data = a.get("bytes") if isinstance(a, dict) else a
                    if not data:
                        continue
                else:
                    v = d[path_col][i]
                    for cand in (base / str(v), f.parent / str(v), Path(str(v))):
                        if cand.exists() and cand.suffix.lower() in AUDIO_EXTS:
                            src = cand
                            break
                    if src is None:
                        missing += 1
                        continue
                uid = d[id_col][i] if id_col and d[id_col][i] is not None else f"{f.stem}_{bi}_{i}"
                w.add(uid,
                      d[text_col][i] if text_col else "",
                      str(d[split_col][i]) if split_col else split,
                      data=data, src=src,
                      speaker=short_hash(d[spk_col][i]) if spk_col else "",
                      gender=d[gen_col][i] if gen_col else "",
                      extra={c: d[c][i] for c in extra_cols},
                      labeled=text_col is not None)
        if missing:
            log(f"    {missing} rows skipped: the audio files are not in this repo")


def add_from_webdataset(w, tars, base):
    """Tar shards where each clip has an audio file plus a .txt or .json file."""

    def flush(key, files, split):
        audio = next(((e, b) for e, b in files.items() if e in AUDIO_EXTS), None)
        if not audio:
            return
        text = ""
        if ".txt" in files:
            text = files[".txt"].decode("utf-8", "replace").strip()
        elif ".json" in files:
            try:
                obj = json.loads(files[".json"])
                tc = pick(list(obj.keys()), TEXT_COLS)
                text = obj.get(tc, "") if tc else ""
            except Exception:
                pass
        w.add(key.replace("/", "_"), text, split, data=audio[1], labeled=bool(text))

    for t in tars:
        split = split_from_path(t.relative_to(base).as_posix())
        with tarfile.open(t) as tf:
            cur_key, files = None, {}
            for m in tf:
                if not m.isfile():
                    continue
                p = Path(m.name)
                key = str(p.parent / p.name.split(".")[0])
                ext = p.suffix.lower()
                if key != cur_key and cur_key is not None:
                    flush(cur_key, files, split)
                    files = {}
                cur_key = key
                files[ext] = tf.extractfile(m).read()
            if cur_key is not None:
                flush(cur_key, files, split)


def add_from_tables(w, tables, base):
    """csv, tsv or jsonl tables that point to audio files on disk."""
    used_any = False
    index = {}
    for q in base.rglob("*"):
        if q.is_file() and q.suffix.lower() in AUDIO_EXTS and ".cache" not in q.parts:
            index.setdefault(q.name.lower(), q)
    for t in tables:
        try:
            rows = read_table(t)
            first = next(rows, None)
        except Exception as e:
            log(f"  Skipping {t.name}: {type(e).__name__}: {e}")
            continue
        if not first or not isinstance(first, dict):
            continue
        cols = list(first.keys())
        fcol, tcol = pick(cols, FILE_COLS), pick(cols, TEXT_COLS)
        if not fcol:
            continue

        def resolve(v):
            if not isinstance(v, str) or not v:
                return None
            for cand in (t.parent / v, t.parent.parent / v, base / v, Path(v)):
                if cand.exists() and cand.suffix.lower() in AUDIO_EXTS:
                    return cand
            return index.get(Path(v).name.lower())

        if resolve(first.get(fcol)) is None:
            continue
        used_any = True
        spk, gen, idc = pick(cols, SPK_COLS), pick(cols, GENDER_COLS), pick(cols, ID_COLS)
        split = split_from_path(t.relative_to(base).as_posix())
        log(f"  {t.relative_to(base)}: file='{fcol}' text='{tcol}'")
        for row in [first, *rows]:
            src = resolve(row.get(fcol))
            if src is None:
                continue
            w.add(row.get(idc) if idc else src.stem, row.get(tcol, "") if tcol else "", split,
                  src=src, speaker=short_hash(row.get(spk)) if spk else "",
                  gender=row.get(gen, "") if gen else "", labeled=bool(tcol))
    return used_any


# ---------------------------------------------------------------------------
# Prepare: one function per source kind
# ---------------------------------------------------------------------------
def prepare_generic(root, name, workers):
    cfg, raw = SOURCES[name], raw_dir(root, name)
    if not raw.exists():
        log("  Not downloaded yet, skipping.")
        return
    for z in sorted(raw.glob("*.zip")):
        safe_extract(z, raw / "extracted")
    pats = cfg.get("patterns")
    def keep(p):
        if ".cache" in p.parts or ".git" in p.parts:
            return False
        return not pats or any(x in p.as_posix() for x in pats)
    pq_files = sorted(p for p in raw.rglob("*.parquet") if keep(p))
    tars = sorted(p for p in list(raw.rglob("*.tar")) + list(raw.rglob("*.tar.gz")) if keep(p))
    tables = sorted(p for ext in ("*.csv", "*.tsv", "*.jsonl") for p in raw.rglob(ext) if keep(p))
    if not (pq_files or tars or tables):
        log("  Could not find a known layout. Top files:")
        for p in sorted(raw.rglob("*"))[:20]:
            log(f"    {p.relative_to(raw)}")
        return
    w = SourceWriter(root, name, workers)
    if pq_files:
        add_from_parquet(w, pq_files, raw)
    elif tables and add_from_tables(w, tables, raw):
        pass
    elif tars:
        add_from_webdataset(w, tars, raw)
    else:
        log("  Tables found but none point to audio files. Inspect this source by hand.")
    w.close()


def prepare_fleurs(root, name, workers):
    raw = raw_dir(root, name)
    if not raw.exists():
        log("  Not downloaded yet, skipping.")
        return
    if not list(raw.rglob("az_az/*.tsv")):
        log("  TSV layout not found, trying parquet layout.")
        return prepare_generic(root, name, workers)
    w = SourceWriter(root, name, workers)
    for split in ("train", "dev", "test"):
        tsvs = list(raw.rglob(f"az_az/{split}.tsv"))
        tars = list(raw.rglob(f"az_az/audio/{split}.tar.gz"))
        if not tsvs or not tars:
            log(f"  FLEURS {split}: missing files")
            continue
        rows = {}
        with open(tsvs[0], encoding="utf-8", newline="") as fh:
            for r in csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
                if len(r) >= 4:
                    rows[Path(r[1]).name] = r
        with tarfile.open(tars[0], "r:gz") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                fname = Path(m.name).name
                r = rows.get(fname)
                if r is None:
                    continue
                w.add(Path(fname).stem, r[2], split, data=tf.extractfile(m).read(),
                      gender=r[6] if len(r) > 6 else "",
                      extra={"sentence_id": r[0], "fleurs_norm": r[3]})
    w.close()


def prepare_common_voice(root, name, workers):
    raw = raw_dir(root, name)
    raw.mkdir(parents=True, exist_ok=True)
    for arc in list(raw.glob("*.tar.gz")) + list(raw.glob("*.tgz")) + list(raw.glob("*.tar")):
        safe_extract(arc, raw / "extracted")
    found = [p.parent for p in raw.rglob("validated.tsv")]
    if not found:
        log("  Common Voice not found. See the manual step in the README.")
        return
    d = found[0]
    split_map = {}
    for split, fn in (("train", "train.tsv"), ("dev", "dev.tsv"), ("test", "test.tsv")):
        for row in read_tsv(d / fn):
            split_map[row["path"]] = split
    w = SourceWriter(root, name, workers)
    for fn, validated in (("validated.tsv", True), ("other.tsv", False)):
        for row in read_tsv(d / fn):
            clip = d / "clips" / row.get("path", "")
            if not clip.is_file():
                continue
            w.add(Path(row["path"]).stem, row.get("sentence", ""),
                  split_map.get(row["path"], "extra" if validated else "unvalidated"),
                  src=clip, speaker=short_hash(row.get("client_id", "")),
                  gender=row.get("gender", "") or row.get("gender_identity", ""),
                  extra={"validated": validated, "up_votes": row.get("up_votes", ""),
                         "down_votes": row.get("down_votes", ""),
                         "accent": row.get("accents", "") or row.get("accent", "")})
    w.close()


def prepare_yodas(root, name, workers):
    raw = raw_dir(root, name)
    subsets = sorted({p.parent.parent for p in raw.rglob("text/*.txt")}) if raw.exists() else []
    if not subsets:
        log("  Not downloaded yet, skipping.")
        return
    w = SourceWriter(root, name, workers)
    for sub in subsets:
        texts = {}
        for t in sorted((sub / "text").glob("*.txt")):
            with open(t, encoding="utf-8") as fh:
                for line in fh:
                    parts = line.rstrip("\n").split(maxsplit=1)
                    if parts:
                        texts[parts[0]] = parts[1] if len(parts) > 1 else ""
        auto = len(sub.name) > 2 and sub.name[2] == "1"
        for tgz in sorted((sub / "audio").glob("*.tar.gz")):
            with tarfile.open(tgz, "r:gz") as tf:
                for m in tf:
                    if not m.isfile() or Path(m.name).suffix.lower() not in AUDIO_EXTS:
                        continue
                    uid = Path(m.name).stem
                    if uid not in texts:
                        continue
                    w.add(uid, texts[uid], "train", data=tf.extractfile(m).read(),
                          speaker=uid[:11],
                          extra={"subset": sub.name, "caption": "auto" if auto else "manual"})
    w.close()


def prepare_voxlingua(root, name, workers):
    raw = raw_dir(root, name)
    z = raw / "az.zip"
    if not z.exists():
        log("  Not downloaded yet, skipping.")
        return
    safe_extract(z, raw / "extracted")
    files = sorted(p for p in (raw / "extracted").rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    w = SourceWriter(root, name, workers)
    for p in files:
        w.add(p.stem, "", "train", src=p, speaker=p.stem.split("__")[0], labeled=False)
    w.close()


PREPARE = {"fleurs": prepare_fleurs, "common_voice": prepare_common_voice, "hf": prepare_generic,
           "yodas": prepare_yodas, "voxlingua": prepare_voxlingua}


def prepare_source(root, name, workers, force=False):
    log(f"\n=== Prepare: {name} ===")
    if (proc_dir(root, name) / ".done").exists() and not force:
        log("  Already prepared (use --force to redo).")
        return
    try:
        PREPARE[SOURCES[name]["kind"]](root, name, workers)
    except Exception as e:
        log(f"  [failed] {name}: {type(e).__name__}: {e}")
        log("  Moving on to the next source. Nothing else is affected.")


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------
CYR = re.compile(r"[\u0400-\u04FF]")
ARAB = re.compile(r"[\u0600-\u06FF]")
SCHWA_FIX = str.maketrans({"\u04d9": "ə", "\u04d8": "Ə", "\u01dd": "ə", "\u018e": "Ə"})


def clean_text(s):
    s = unicodedata.normalize("NFC", s or "")
    s = s.translate(SCHWA_FIX)            # Cyrillic or look-alike schwa to Azerbaijani ə
    s = s.replace("\u0307", "")           # stray combining dot (FLEURS i-dot bug)
    s = re.sub(r"[\u200b\u200e\u200f\ufeff\u00ad]", "", s)  # keep ZWNJ, needed in Arabic script
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    return re.sub(r"\s+", " ", s).strip()


def az_lower(s):
    return s.replace("I", "ı").replace("İ", "i").lower()


def norm_text(s):
    s = az_lower(s)
    s = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in s)
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------------------
# Combine
# ---------------------------------------------------------------------------
def eval_role(r):
    if r["source"] == "fleurs" and r["orig_split"] in ("test", "dev"):
        return "test_fleurs" if r["orig_split"] == "test" else "dev"
    if r["source"] == "common_voice" and r["orig_split"] in ("test", "dev"):
        return "test_cv" if r["orig_split"] == "test" else "dev"
    return None


def combine(root):
    log("\n=== Combine ===")
    recs = []
    for name in SOURCES:
        m = proc_dir(root, name) / "manifest.jsonl"
        if not m.exists():
            log(f"  {name}: not prepared, skipped")
            continue
        with open(m, encoding="utf-8") as fh:
            n = 0
            for line in fh:
                recs.append(json.loads(line))
                n += 1
        log(f"  {name}: {n} clips")
    if not recs:
        log("  Nothing to combine yet.")
        return

    for r in recs:
        r["text"] = clean_text(r["text_raw"])
        r["text_norm"] = norm_text(r["text"])
        f = []
        dur = r["duration"]
        if r["labeled"]:
            if not r["text_norm"]:
                f.append("empty_text")
            if re.search(r"\d", r["text"]):
                f.append("has_digits")
            if CYR.search(r["text"]):
                f.append("has_cyrillic")
            if ARAB.search(r["text"]) and r["script"] != "azb":
                f.append("has_arabic")
            if dur > 1.0 and r["text_norm"]:
                cps = len(r["text_norm"].replace(" ", "")) / dur
                if cps < 3 or cps > 30:
                    f.append("bad_speech_rate")
        if dur < 0.5:
            f.append("too_short")
        if dur > 30.0:
            f.append("too_long")
        r["flags"] = f

    protected_text = {r["text_norm"] for r in recs
                      if eval_role(r) and len(r["text_norm"].split()) >= 3}
    protected_spk = {(r["source"], r["speaker"]) for r in recs if eval_role(r) and r["speaker"]}

    recs.sort(key=lambda r: SOURCES[r["source"]]["priority"])
    seen = {}
    for r in recs:
        role = eval_role(r)
        key = (r["text_norm"], round(r["duration"], 1))
        if role:
            r["split"] = role
            seen.setdefault(key, r["id"])
            continue
        if not r["labeled"]:
            r["split"] = "unlabeled"
            continue
        if r["text_norm"] in protected_text:
            r["flags"].append("leak_eval_text")
        if (r["source"], r["speaker"]) in protected_spk:
            r["flags"].append("eval_speaker")
        if r["text_norm"] and key in seen:
            r["flags"].append("duplicate")
            r["duplicate_of"] = seen[key]
        else:
            seen[key] = r["id"]
        if BLOCKING_FLAGS & set(r["flags"]):
            r["split"] = "rejected"
        elif r["script"] == "azb":
            r["split"] = "azb"
        else:
            r["split"] = "train"

    out = root / "manifests"
    out.mkdir(parents=True, exist_ok=True)
    handles = {}

    def write(fname, r):
        if fname not in handles:
            handles[fname] = open(out / fname, "w", encoding="utf-8")
        handles[fname].write(json.dumps(r, ensure_ascii=False) + "\n")

    for r in recs:
        write("all.jsonl", r)
        write(f"{r['split']}.jsonl", r)
        if r["split"] == "train" and r["commercial_ok"]:
            write("train_commercial.jsonl", r)
    for h in handles.values():
        h.close()

    hours = defaultdict(float)
    counts = Counter()
    flag_counts = Counter()
    for r in recs:
        hours[(r["source"], r["split"])] += r["duration"] / 3600
        counts[(r["source"], r["split"])] += 1
        flag_counts.update(r["flags"])
    splits = sorted({s for _, s in hours})
    with open(out / "summary.csv", "w", encoding="utf-8", newline="") as fh:
        cw = csv.writer(fh)
        cw.writerow(["source", "split", "clips", "hours", "license", "commercial_ok"])
        for (src, sp), h in sorted(hours.items()):
            cw.writerow([src, sp, counts[(src, sp)], round(h, 2),
                         SOURCES[src]["license"], SOURCES[src]["commercial"]])

    log("\nHours per source and split:")
    log(f"  {'source':<18}" + "".join(f"{s:>13}" for s in splits))
    for src in SOURCES:
        if any((src, s) in hours for s in splits):
            log(f"  {src:<18}" + "".join(f"{hours.get((src, s), 0):>13.1f}" for s in splits))
    log(f"  {'TOTAL':<18}" + "".join(
        f"{sum(v for (a, b), v in hours.items() if b == s):>13.1f}" for s in splits))
    log("\nFlag counts: " + ", ".join(f"{k}={v}" for k, v in flag_counts.most_common()))
    log(f"\nManifests written to {out}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def cmd_list():
    log("Open sources this script handles:\n")
    for name, c in SOURCES.items():
        log(f"  {name:<18} {c['hours']:<18} {c['license']:<38} "
            f"commercial={'yes' if c['commercial'] else 'no '}  {c['note']}")
    log("\nNot openly downloadable (contact the owners):\n")
    for n, what, who in NOT_OPEN:
        log(f"  {n:<32} {what:<55} {who}")


def main():
    ap = argparse.ArgumentParser(description="Collect all open Azerbaijani ASR data.")
    ap.add_argument("command", choices=["list", "download", "prepare", "combine", "all"])
    ap.add_argument("--root", default="AZ_ASR_DATA", help="where everything is stored")
    ap.add_argument("--only", nargs="+", choices=list(SOURCES), help="limit to these sources")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--force", action="store_true", help="redo prepare even if done")
    args = ap.parse_args()

    if args.command == "list":
        return cmd_list()

    root = Path(args.root).resolve()
    names = args.only or list(SOURCES)
    if args.command in ("download", "prepare", "all"):
        check_disk(root)
    if args.command in ("prepare", "all") and not shutil.which("ffmpeg"):
        log("Warning: ffmpeg not found. Most audio still works, but some formats may fail.")

    if args.command in ("download", "all"):
        for n in names:
            download_source(root, n)
    if args.command in ("prepare", "all"):
        for n in names:
            prepare_source(root, n, args.workers, args.force)
    if args.command in ("combine", "all"):
        combine(root)


if __name__ == "__main__":
    main()