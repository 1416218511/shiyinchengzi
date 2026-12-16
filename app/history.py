# -*- coding: utf-8 -*-
"""转写/导出历史：每次转写自动留一条记录，导出后把 TXT/SRT 路径挂到记录上。"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional

from .common import OUTPUTS_DIR

HISTORY_FILE = OUTPUTS_DIR / "history.json"


def _seg(s: dict) -> dict:
    """记录里只留必要字段；多人结果额外带 speaker，重新打开也能显示和导出。"""
    d = {"start": s.get("start", 0), "end": s.get("end", 0),
         "text": s.get("text", "")}
    if s.get("speaker"):
        d["speaker"] = s["speaker"]
    return d


def _load() -> list:
    try:
        data = json.loads(HISTORY_FILE.read_text("utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save(records: list):
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = HISTORY_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(records, ensure_ascii=False, indent=1), "utf-8")
    os.replace(tmp, HISTORY_FILE)


def _new_id(records: list) -> str:
    base = time.strftime("%Y%m%d-%H%M%S")
    used = {r.get("id") for r in records}
    rid, n = base, 1
    while rid in used:
        n += 1
        rid = f"{base}-{n}"
    return rid


def all_records() -> list:
    return sorted(_load(), key=lambda r: float(r.get("created", 0)), reverse=True)


def add_transcription(res: dict, engine_name: str, model_name: str) -> dict:
    records = _load()
    rid = _new_id(records)
    segs = [_seg(s) for s in res.get("segments", [])]
    source = res.get("path", "")
    title = Path(source).stem if source else "未命名"
    rec = {
        "id": rid,
        "created": time.time(),
        "title": title,
        "source": source,
        "engine": engine_name,
        "model": model_name,
        "language": res.get("language", ""),
        "duration": float(res.get("duration", 0) or 0),
        "clip_start": float(res.get("clip_start", 0) or 0),
        "clip_end": res.get("clip_end"),
        "seconds": float(res.get("seconds", 0) or 0),
        "segments": len(segs),
        "text": res.get("text", ""),
        "segs": segs,
        "txt": "",
        "srt": "",
        "kind": "transcribe",
    }
    records.append(rec)
    _save(records)
    return rec


def attach_export(rid: str, kind: str, path: str):
    records = _load()
    for rec in records:
        if rec.get("id") == rid:
            rec[kind] = path
            rec["last_export"] = path
            rec["last_export_kind"] = kind
            rec["created"] = rec.get("created") or time.time()
            break
    _save(records)


def update_segments(rid: str, segs: list, text: str):
    """逐句改字后同步记录，避免记录里还是旧文本。"""
    if not rid:
        return
    records = _load()
    for rec in records:
        if rec.get("id") == rid:
            rec["segs"] = [_seg(s) for s in segs]
            rec["segments"] = len(rec["segs"])
            rec["text"] = text
            break
    _save(records)


def remove(rid: str):
    records = [r for r in _load() if r.get("id") != rid]
    _save(records)


def _referenced_files(records: list) -> set:
    refs = set()
    for r in records:
        for key in ("txt", "srt", "ass", "vtt", "json", "last_export"):
            p = (r.get(key) or "").strip()
            if p:
                refs.add(os.path.normcase(os.path.abspath(p)))
    return refs


def scan_exported_files() -> list:
    """把 outputs\\字幕 里没进历史的旧文件补成记录，避免老导出“消失”。"""
    records = _load()
    refs = _referenced_files(records)
    added = []
    folder = OUTPUTS_DIR / "字幕"
    folder.mkdir(parents=True, exist_ok=True)
    for f in folder.glob("*.*"):
        if f.suffix.lower() not in (".txt", ".srt"):
            continue
        if os.path.normcase(os.path.abspath(str(f))) in refs:
            continue
        rid = _new_id(records)
        st = f.stat()
        rec = {
            "id": rid,
            "created": st.st_mtime,
            "title": f.stem,
            "source": "",
            "engine": "",
            "model": "",
            "language": "",
            "duration": 0.0,
            "segments": 0,
            "text": "",
            "segs": [],
            "txt": str(f) if f.suffix.lower() == ".txt" else "",
            "srt": str(f) if f.suffix.lower() == ".srt" else "",
            "kind": "file",
        }
        records.append(rec)
        added.append(rec)
    if added:
        _save(records)
    return added
