# -*- coding: utf-8 -*-
"""拾音成字 · 本地开放 API（v1）

给网页、剪映脚本、Python/Java 等外部程序调用。设计原则：

* **独立进程**：这个模块不 import Qt，只依赖 asr / align，所以服务挂了、卡了，
  桌面界面完全不受影响；反过来界面正在转写时，API 也能自己跑。
* **串行**：一个 worker 线程排队跑，模型只加载一次，不会两个任务抢显存/内存。
* **本机**：默认只监听 127.0.0.1:8765；要给局域网或别的机器用，改 config.json 的
  api_host，并且一定要设 api_token。
* **有硬上限**：单次上传 2 GB、排队 3 个、单任务 30 分钟，超时会让任务自己停下。

端点：
    GET  /                  浏览器里打开就是接口测试台
    GET  /health            服务状态、模型状态、排队情况
    GET  /openapi.json      机器可读的接口描述（给别的软件自动生成客户端用）
    POST /v1/transcribe     音频/视频 → 字幕（whisper 或 sensevoice）
    POST /v1/align          音频/视频 + 文稿 → 按真实时间点分行
    POST /v1/script         只有文稿 → 按语速估时间轴
    POST /v1/punctuate      纯文字 → 补标点

上传方式三选一：
    1. multipart/form-data，文件字段名 file（也认 audio / video），其余参数当普通字段；
    2. JSON，{"path": "D:\\\\素材\\\\a.mp4", "text": "文稿..."}，直接读本机文件，不传字节；
    3. 原始字节体（Content-Type: audio/* 或 video/*），文件名放 ?filename=a.mp3。
"""
from __future__ import annotations

import io
import json
import mimetypes
import os
import queue
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .common import AUDIO_EXTS, VIDEO_EXTS, Config, log

API_VERSION = "1.0"


# ---------------------------------------------------------------- 错误类型
class ApiError(Exception):
    code = 400

    def __init__(self, message: str, code: int = None):
        super().__init__(message)
        if code:
            self.code = code


class Busy(ApiError):
    code = 429


class Unauthorized(ApiError):
    code = 401


class TooLarge(ApiError):
    code = 413


# ---------------------------------------------------------------- 任务队列
class Task:
    """一个待执行的识别任务；cancelled 给引擎里的 should_stop 用。"""

    def __init__(self, name: str, fn):
        self.name = name
        self.fn = fn
        self.cancelled = threading.Event()
        self.done = threading.Event()
        self.result = None
        self.error: Exception | None = None
        self.started = 0.0
        self.progress = ""

    def should_stop(self) -> bool:
        return self.cancelled.is_set()

    def note(self, text: str):
        self.progress = text


class Worker:
    """单线程串行执行，队列满了直接拒绝，不堆积。"""

    def __init__(self, max_queue: int = 3, timeout: float = 1800.0):
        self.q: queue.Queue = queue.Queue(maxsize=max(1, int(max_queue)))
        self.timeout = timeout
        self.current: Task | None = None
        self.done_count = 0
        self.failed_count = 0
        self.started_at = time.time()
        threading.Thread(target=self._loop, name="api-worker", daemon=True).start()

    def _loop(self):
        while True:
            task = self.q.get()
            self.current = task
            task.started = time.time()
            try:
                task.result = task.fn(task)
            except Exception as e:                      # noqa: BLE001 任务异常要带回请求方
                task.error = e
                if str(e) != "已取消":
                    self.failed_count += 1
                    log("API 任务失败：\n" + traceback.format_exc())
            finally:
                self.current = None
                self.done_count += 1
                task.done.set()

    def run(self, task: Task, timeout: float | None = None):
        wait = float(timeout or self.timeout)
        try:
            self.q.put_nowait(task)
        except queue.Full:
            raise Busy("队列满了（最多排 3 个任务），等前面的跑完再试")
        if not task.done.wait(wait):
            task.cancelled.set()                        # 让引擎里的循环自己退出
            task.done.wait(15)
            raise ApiError(f"任务超过 {int(wait)} 秒还没跑完，已取消", 504)
        if task.error is not None:
            raise ApiError(str(task.error), 500)
        return task.result


# ---------------------------------------------------------------- multipart 解析
class _Reader:
    """顺序读文件的小缓冲器，专门给 multipart 用，避免整段 body 进内存。"""

    def __init__(self, fp, size: int = 1 << 18):
        self.fp = fp
        self.buf = b""
        self.size = size

    def _fill(self) -> bool:
        chunk = self.fp.read(self.size)
        if not chunk:
            return False
        self.buf += chunk
        return True

    def readline(self, limit: int = 65536) -> bytes:
        while b"\r\n" not in self.buf:
            if len(self.buf) > limit or not self._fill():
                line, self.buf = self.buf, b""
                return line
        i = self.buf.index(b"\r\n")
        line, self.buf = self.buf[:i], self.buf[i + 2:]
        return line

    def pump(self, delim: bytes, out) -> bool:
        """把内容写进 out，读到 delim 为止。返回 True=后面还有 part。"""
        keep = len(delim)
        while True:
            i = self.buf.find(delim)
            if i >= 0:
                after = i + keep
                tail = self.buf[after:]
                if len(tail) < 2 and self._fill():
                    continue
                if tail.startswith(b"--"):
                    out.write(self.buf[:i])
                    self.buf = b""
                    return False
                if tail.startswith(b"\r\n"):
                    out.write(self.buf[:i])
                    self.buf = tail[2:]
                    return True
                out.write(self.buf[:after])              # 内容里的假边界，跳过继续找
                self.buf = tail
                continue
            if len(self.buf) > keep:
                out.write(self.buf[:-keep])
                self.buf = self.buf[-keep:]
            if not self._fill():
                out.write(self.buf)
                self.buf = b""
                return False


def _disp_value(raw: bytes, key: str) -> str | None:
    m = re.search(rb'%s="([^"]*)"' % key.encode(), raw)
    if m:
        return m.group(1).decode("utf-8", "replace")
    m = re.search(rb"%s\*=[^']*''([^;\r\n]+)" % key.encode(), raw)
    if m:
        return urllib.parse.unquote(m.group(1).decode("utf-8", "replace"))
    return None


def parse_multipart(fp, boundary: str, tmpdir: Path):
    """返回 (fields, files)；files[name] = (文件名, 临时路径, 字节数)。"""
    r = _Reader(fp)
    delim = b"\r\n--" + boundary.encode("utf-8")
    first = r.readline()
    if first.strip() != b"--" + boundary.encode("utf-8"):
        raise ApiError("multipart 格式不对，第一行不是边界")
    fields: dict[str, str] = {}
    files: dict[str, tuple] = {}
    while True:
        head = bytearray()
        while True:
            line = r.readline()
            if not line:
                break
            if line == b"":
                break
            head += line + b"\r\n"
            if len(head) > 65536:
                raise ApiError("multipart 头部太长")
        if not head:
            break
        raw_head = bytes(head)
        cd = b""
        for line in raw_head.split(b"\r\n"):
            if line.lower().startswith(b"content-disposition:"):
                cd = line
                break
        name = _disp_value(cd, "name") or ""
        filename = _disp_value(cd, "filename")
        if filename:
            suffix = Path(filename).suffix[:12]
            fd, tmp = tempfile.mkstemp(prefix="up_", suffix=suffix, dir=str(tmpdir))
            with os.fdopen(fd, "wb") as out:
                more = r.pump(delim, out)
            size = Path(tmp).stat().st_size
            if filename.strip():
                files[name or "file"] = (filename, tmp, size)
            else:
                Path(tmp).unlink(missing_ok=True)
        else:
            buf = io.BytesIO()
            more = r.pump(delim, buf)
            fields[name] = buf.getvalue().decode("utf-8", "replace")
        if not more:
            break
    return fields, files


# ---------------------------------------------------------------- 业务任务
def _cfg() -> Config:
    return Config()


def _bool(v, default=False) -> bool:
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() not in ("0", "false", "no", "off", "否")


def _num(v, default: float) -> float:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _need_text(params: dict) -> str:
    text = params.get("text") or params.get("script") or params.get("稿子") or ""
    if not str(text).strip():
        raise ApiError("缺少 text：要把文稿内容放在 text 字段里（JSON 或表单字段）")
    return str(text)


def _result_payload(res: dict, elapsed: float, extra: dict | None = None) -> dict:
    from . import asr

    data = json.loads(asr.to_json(res))
    data["elapsed"] = round(time.time() - elapsed, 2)
    if extra:
        data.update(extra)
    return data


def _export_text(res: dict, fmt: str):
    """把结果导成指定格式，返回 (文本, Content-Type, 扩展名)。"""
    from . import asr

    fmt = (fmt or "json").lower()
    if fmt in ("srt", "subrip"):
        return asr.to_srt(res), "text/plain; charset=utf-8", "srt"
    if fmt in ("vtt", "webvtt"):
        return asr.to_vtt(res), "text/vtt; charset=utf-8", "vtt"
    if fmt == "ass":
        return asr.to_ass(res), "text/plain; charset=utf-8", "ass"
    if fmt == "txt":
        return asr.to_txt(res), "text/plain; charset=utf-8", "txt"
    return asr.to_json(res), "application/json; charset=utf-8", "json"


def _check_media(path: str):
    ext = Path(path).suffix.lower().lstrip(".")
    if ext in (AUDIO_EXTS | VIDEO_EXTS):
        return
    from .common import probe_duration

    if probe_duration(path) <= 0:
        raise ApiError(f"这个文件读不出音轨（{Path(path).name}），"
                       f"支持的格式：{', '.join(sorted(AUDIO_EXTS | VIDEO_EXTS))}", 415)


def task_transcribe(task: Task, params: dict, path: str):
    from . import asr

    cfg = _cfg()
    engine = (params.get("engine") or "whisper").lower()
    if engine in ("sense", "sensevoice", "sv"):
        size = "sense"
    else:
        size = str(params.get("model") or cfg.get("whisper_size") or "medium")
    language = str(params.get("language") or "auto")
    hotwords = str(params.get("hotwords") or "")
    start = _num(params.get("start"), 0.0)
    end = _num(params.get("end"), 0.0) or None
    t0 = time.time()
    task.note(f"转写中 · {Path(path).name}")
    if engine in ("sense", "sensevoice", "sv"):
        res = asr.SenseEngine.transcribe(path, progress=task.note, should_stop=task.should_stop,
                                         start=start, end=end, hotwords=hotwords)
    else:
        res = asr.AsrEngine.transcribe(path, language=language, size=size,
                                       progress=task.note, should_stop=task.should_stop,
                                       start=start, end=end, hotwords=hotwords)
    if _bool(params.get("punct"), True):
        res = asr.punctuate_result(res)
    if _bool(params.get("refine"), True) and res.get("engine") != "sense":
        res = asr.refine_segments(res, int(_num(params.get("max_len"), 22)))
    return _result_payload(res, t0, {"file": Path(path).name, "model": size})


def task_align(task: Task, params: dict, path: str, text: str):
    from . import align

    cfg = _cfg()
    t0 = time.time()
    task.note(f"对轴中 · {Path(path).name}")
    cues, ratio, total = align.align_cues(
        path, text,
        size=str(params.get("model") or cfg.get("whisper_size") or "medium"),
        language=str(params.get("language") or "auto"),
        max_chars=int(_num(params.get("max_chars"), 16)),
        min_dur=_num(params.get("min_dur"), 0.8),
        max_dur=_num(params.get("max_dur"), 8.0),
        hold=_num(params.get("hold"), 0.12),
        hotwords=str(params.get("hotwords") or ""),
        progress=task.note,
        should_stop=task.should_stop,
    )
    res = align.cues_to_result(cues, path=path, engine="align",
                               extra={"match": round(float(ratio), 4)})
    res["duration"] = float(total or res.get("duration") or 0)
    data = _result_payload(res, t0, {"file": Path(path).name, "match": round(float(ratio), 4)})
    data["chars"] = len(text)
    return data


def task_script(task: Task, params: dict, text: str):
    from . import align

    t0 = time.time()
    rate = _num(params.get("rate"), 4.3)
    max_chars = int(_num(params.get("max_chars"), 16))
    cues = align.estimate_cues(text, rate=rate, max_chars=max_chars,
                               min_dur=_num(params.get("min_dur"), 1.2),
                               max_dur=_num(params.get("max_dur"), 6.0),
                               gap=_num(params.get("gap"), 0.30),
                               progress=task.note)
    if not cues:
        raise ApiError("文稿切不出行，检查一下内容")
    res = align.cues_to_result(cues, engine="estimate")
    return _result_payload(res, t0, {"rate": rate, "chars": len(text)})


def task_punctuate(task: Task, params: dict, text: str):
    from . import asr

    t0 = time.time()
    lines = [ln for ln in re.split(r"\r?\n", text)]
    out = [asr.add_punctuation(ln.strip()) if ln.strip() else "" for ln in lines]
    return {"text": "\n".join(out), "elapsed": round(time.time() - t0, 2)}


# ---------------------------------------------------------------- HTTP 处理
class Handler(BaseHTTPRequestHandler):
    server_version = "ShiYinChengZiAPI/" + API_VERSION
    protocol_version = "HTTP/1.1"

    # 由 serve() 注入
    worker: Worker = None
    cfg: Config = None
    default_model: str = "medium"

    # ---- 基础
    def log_message(self, fmt, *args):      # 默认会往 stderr 打，改成写日志文件
        log(f"API {self.address_string()} {fmt % args}")

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-API-Token")
        self.send_header("Access-Control-Max-Age", "86400")
        self.send_header("X-Api-Version", API_VERSION)

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _json(self, obj, code: int = 200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send(code, body, "application/json; charset=utf-8")

    def _fail(self, code: int, message: str):
        self._json({"ok": False, "error": message, "code": code}, code)

    # ---- 鉴权
    def _auth(self, query: dict):
        token = str(self.cfg.get("api_token") or "").strip()
        if not token:
            return
        got = (self.headers.get("X-API-Token") or query.get("token", [""])[0] or "").strip()
        if got != token:
            raise Unauthorized("Token 不对，请在请求头 X-API-Token 里带上 config.json 里的 api_token")

    # ---- 读请求体
    def _read_body(self, tmpdir: Path):
        """返回 (fields, files)；文件已落盘到 tmpdir。"""
        length = int(self.headers.get("Content-Length") or 0)
        ctype = (self.headers.get("Content-Type") or "").lower()
        max_bytes = int(_num(self.cfg.get("api_max_mb"), 2048)) * 1024 * 1024
        if length <= 0:
            return {}, {}
        if length > max_bytes:
            raise TooLarge(f"文件太大（{length / 1048576:.0f} MB），上限 "
                           f"{int(max_bytes / 1048576)} MB，可在 config.json 调 api_max_mb")

        if "multipart/form-data" in ctype:
            m = re.search(r'boundary="?([^";]+)"?', self.headers.get("Content-Type") or "")
            if not m:
                raise ApiError("multipart 缺少 boundary")
            with tempfile.TemporaryFile() as body:
                left = length
                while left > 0:
                    chunk = self.rfile.read(min(1 << 20, left))
                    if not chunk:
                        break
                    body.write(chunk)
                    left -= len(chunk)
                body.seek(0)
                return parse_multipart(body, m.group(1), tmpdir)

        if "application/json" in ctype:
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception:
                raise ApiError("JSON 解析失败，检查一下 body")
            if not isinstance(data, dict):
                raise ApiError("JSON body 必须是对象")
            return {k: ("" if v is None else str(v) if not isinstance(v, (dict, list)) else
                        json.dumps(v, ensure_ascii=False)) for k, v in data.items()}, {}

        # 原始字节（audio/* video/* application/octet-stream）
        name = "upload.bin"
        cd = self.headers.get("Content-Disposition") or ""
        m = re.search(r'filename="?([^";]+)"?', cd)
        if m:
            name = m.group(1)
        suffix = Path(name).suffix or (mimetypes.guess_extension(ctype.split(";")[0].strip()) or ".bin")
        fd, tmp = tempfile.mkstemp(prefix="raw_", suffix=suffix, dir=str(tmpdir))
        with os.fdopen(fd, "wb") as out:
            left = length
            while left > 0:
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                out.write(chunk)
                left -= len(chunk)
        return {}, {"file": (name, tmp, Path(tmp).stat().st_size)}

    # ---- 路由
    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self._cors()
        self.end_headers()

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = urllib.parse.parse_qs(parsed.query)
        try:
            self._auth(query)
            if path == "/":
                self._send(200, _console_html(self._port()).encode("utf-8"),
                           "text/html; charset=utf-8")
            elif path == "/health":
                self._json(self._health())
            elif path == "/openapi.json":
                self._json(_openapi(self._port()))
            elif path in ("/favicon.ico",):
                self._send(204, b"", "image/x-icon")
            else:
                self._fail(404, f"没有这个接口：{path}")
        except ApiError as e:
            self._fail(e.code, str(e))
        except Exception as e:                          # noqa: BLE001
            log("API GET 异常：\n" + traceback.format_exc())
            self._fail(500, f"服务内部错误：{e}")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/")
        query = urllib.parse.parse_qs(parsed.query)
        tmpdir = Path(tempfile.mkdtemp(prefix="shiyin_api_"))
        try:
            self._auth(query)
            if path not in ("/v1/transcribe", "/v1/align", "/v1/script", "/v1/punctuate"):
                raise ApiError(f"没有这个接口：{path}", 404)
            fields, files = self._read_body(tmpdir)
            params = {k: v[0] for k, v in query.items()}
            params.update(fields)
            fmt = (params.get("format") or "json").lower()

            if path == "/v1/punctuate":
                text = _need_text(params)
                data = self.worker.run(Task("punctuate", lambda t: task_punctuate(t, params, text)))
                return self._json({"ok": True, "data": data})

            if path == "/v1/script":
                text = _need_text(params)
                data = self.worker.run(Task("script", lambda t: task_script(t, params, text)))
                res = _payload_to_result(data)
                return self._out(res, fmt, data)

            media = _pick_file(params, files)
            _check_media(media)
            if path == "/v1/transcribe":
                data = self.worker.run(Task("transcribe", lambda t: task_transcribe(t, params, media)))
                res = _payload_to_result(data)
                return self._out(res, fmt, data)

            text = _need_text(params)
            data = self.worker.run(Task("align", lambda t: task_align(t, params, media, text)))
            res = _payload_to_result(data)
            return self._out(res, fmt, data)
        except Busy as e:
            self._fail(e.code, str(e))
        except Unauthorized as e:
            self._fail(e.code, str(e))
        except (TooLarge, ApiError) as e:
            self._fail(e.code, str(e))
        except Exception as e:                          # noqa: BLE001
            log("API POST 异常：\n" + traceback.format_exc())
            self._fail(500, f"服务内部错误：{e}")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    # ---- 输出
    def _out(self, res: dict, fmt: str, data: dict):
        if fmt in ("", "json"):
            return self._json({"ok": True, "data": data})
        text, ctype, ext = _export_text(res, fmt)
        name = f"{Path(data.get('file', 'result')).stem}.{ext}" if data.get("file") else f"result.{ext}"
        head = {"Content-Disposition": f"attachment; filename*=UTF-8''{urllib.parse.quote(name)}"}
        self._send(200, text.encode("utf-8"), ctype, head)

    def _port(self) -> int:
        try:
            return int(self.server.server_address[1])
        except Exception:
            return 0

    def _health(self) -> dict:
        from . import asr

        w = self.worker
        busy = w.current
        return {
            "ok": True,
            "app": "拾音成字",
            "api_version": API_VERSION,
            "uptime": round(time.time() - w.started_at, 1),
            "busy": bool(busy),
            "current": {
                "task": busy.name if busy else "",
                "progress": busy.progress if busy else "",
                "seconds": round(time.time() - busy.started, 1) if busy else 0,
            },
            "queued": w.q.qsize(),
            "done": w.done_count,
            "failed": w.failed_count,
            "timeout": w.timeout,
            "max_upload_mb": int(_num(self.cfg.get("api_max_mb"), 2048)),
            "model_loaded": asr.AsrEngine.loaded_size(),
            "model_device": asr.AsrEngine.device_text(),
            "token_required": bool(str(self.cfg.get("api_token") or "").strip()),
        }


def _pick_file(params: dict, files: dict) -> str:
    for key in ("file", "audio", "video", "media", "upload"):
        if key in files:
            return files[key][1]
    if files:
        return next(iter(files.values()))[1]
    path = str(params.get("path") or params.get("file") or "").strip().strip('"')
    if path and Path(path).is_file():
        return path
    if path:
        raise ApiError(f"找不到文件：{path}（要传本机绝对路径，或直接把文件作为 file 字段上传）")
    raise ApiError("没有收到文件：用 multipart 传 file 字段，或 JSON 里给 path")


def _payload_to_result(data: dict) -> dict:
    """把返回给客户端的段结构还原成 asr/align 认的 result，用于导出 srt 等。"""
    return {
        "segments": data.get("segments") or [],
        "language": data.get("language", ""),
        "duration": data.get("duration", 0),
        "text": data.get("text", ""),
        "engine": data.get("engine", "api"),
        "path": data.get("file", ""),
    }


# ---------------------------------------------------------------- 文档
def _openapi(port: int) -> dict:
    part = {"type": "object", "properties": {}}
    seg = {"type": "object", "properties": {
        "start": {"type": "number"}, "end": {"type": "number"},
        "text": {"type": "string"}, "conf": {"type": "number"}}}
    data_schema = {
        "type": "object",
        "properties": {
            "engine": {"type": "string"}, "language": {"type": "string"},
            "duration": {"type": "number"}, "text": {"type": "string"},
            "segments": {"type": "array", "items": seg},
            "elapsed": {"type": "number"}, "file": {"type": "string"},
            "match": {"type": "number"},
        },
    }
    return {
        "openapi": "3.1.0",
        "info": {"title": "拾音成字 · 本地 API", "version": API_VERSION,
                 "description": "音频/视频转字幕、文稿对轴、文稿估时间轴、补标点。只监听本机。"},
        "servers": [{"url": f"http://127.0.0.1:{port}"}],
        "paths": {
            "/health": {"get": {"summary": "服务状态", "responses": {"200": {"description": "ok"}}}},
            "/v1/transcribe": {"post": {
                "summary": "音频/视频 → 字幕",
                "requestBody": {"content": {"multipart/form-data": {"schema": {
                    "type": "object",
                    "properties": {
                        "file": {"type": "string", "format": "binary"},
                        "engine": {"type": "string", "enum": ["whisper", "sense"]},
                        "model": {"type": "string", "enum": ["tiny", "base", "small", "medium", "large-v3"]},
                        "language": {"type": "string", "default": "auto"},
                        "hotwords": {"type": "string"},
                        "start": {"type": "number"}, "end": {"type": "number"},
                        "punct": {"type": "boolean"}, "refine": {"type": "boolean"},
                        "max_len": {"type": "integer"},
                        "format": {"type": "string", "enum": ["json", "srt", "vtt", "ass", "txt"]},
                    }}}}},
                "responses": {"200": {"description": "识别结果"}}}},
            "/v1/align": {"post": {
                "summary": "音频/视频 + 文稿 → 按真实时间点分行",
                "requestBody": {"content": {"multipart/form-data": {"schema": {
                    "type": "object",
                    "properties": {
                        "file": {"type": "string", "format": "binary"},
                        "text": {"type": "string", "description": "校对稿全文"},
                        "model": {"type": "string"}, "language": {"type": "string"},
                        "max_chars": {"type": "integer", "default": 16},
                        "format": {"type": "string", "enum": ["json", "srt", "vtt", "ass", "txt"]},
                    }}}}},
                "responses": {"200": {"description": "对齐结果"}}}},
            "/v1/script": {"post": {
                "summary": "只有文稿 → 按语速估时间轴",
                "requestBody": {"content": {"application/json": {"schema": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}, "rate": {"type": "number"},
                                   "max_chars": {"type": "integer"}, "format": {"type": "string"}}}}}},
                "responses": {"200": {"description": "估时结果"}}}},
            "/v1/punctuate": {"post": {
                "summary": "给没有标点的文字补标点",
                "requestBody": {"content": {"application/json": {"schema": {
                    "type": "object", "properties": {"text": {"type": "string"}}}}}},
                "responses": {"200": {"description": "带标点的文字"}}}},
        },
        "components": {"schemas": {"Result": data_schema, "Envelope": part}},
    }


def _console_html(port: int) -> str:
    html = _CONSOLE
    return html.replace("__PORT__", str(port))


# ---------------------------------------------------------------- 启动
def serve(host: str = "", port: int = 0):
    cfg = Config()
    host = host or str(cfg.get("api_host") or "127.0.0.1")
    port = int(port or _num(cfg.get("api_port"), 8765))
    worker = Worker(max_queue=int(_num(cfg.get("api_queue"), 3)),
                    timeout=_num(cfg.get("api_timeout"), 1800))
    # 临时给别的机器/程序开权限时，可以用环境变量 SHIYIN_API_TOKEN 覆盖，不用改 config.json
    env_token = os.environ.get("SHIYIN_API_TOKEN", "").strip()
    if env_token:
        cfg.set("api_token", env_token)
    Handler.worker = worker
    Handler.cfg = cfg
    Handler.default_model = str(cfg.get("whisper_size") or "medium")

    try:
        httpd = ThreadingHTTPServer((host, port), Handler)
    except OSError as e:
        print(f"启动失败：{host}:{port} 被占用或无法绑定（{e}）")
        print("如果软件已经在跑一份 API，直接用它就行；要换端口改 config.json 的 api_port。")
        return 2
    httpd.daemon_threads = True
    token = str(cfg.get("api_token") or "").strip()
    print("=" * 56)
    print("  拾音成字 · 本地 API 已启动")
    print(f"  地址：http://{host}:{port}")
    print(f"  测试台：http://127.0.0.1:{port}/")
    print(f"  状态：http://127.0.0.1:{port}/health")
    print(f"  鉴权：{'已开启（X-API-Token）' if token else '未设置 token，仅本机可用'}")
    print("  按 Ctrl+C 退出。这个窗口关掉服务就停了。")
    print("=" * 56)
    log(f"API 服务启动 {host}:{port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        httpd.server_close()
        log("API 服务停止")
    return 0


_CONSOLE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>拾音成字 · 接口测试台</title>
<style>
:root{--bg:#0A0D11;--card:#141A21;--panel:#1A212A;--line:#232B36;--line2:#2E3846;
--text:#E8EDF4;--sub:#8D97A6;--accent:#2ED3B7;--dim:#1E5B52}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);
font:14px/1.6 "Microsoft YaHei","PingFang SC",system-ui,sans-serif;padding:28px 32px}
h1{font-size:19px;margin:0 0 4px;font-weight:600;letter-spacing:.5px}
h1 i{color:var(--accent);font-style:normal}
.sub{color:var(--sub);font-size:12.5px;margin-bottom:20px}
.wrap{max-width:1060px}
.row{display:flex;gap:16px;flex-wrap:wrap}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;flex:1;min-width:320px}
.card h2{font-size:13px;color:var(--sub);font-weight:500;margin:0 0 12px;letter-spacing:.6px}
label{display:block;font-size:12px;color:var(--sub);margin:10px 0 4px}
input[type=text],select,textarea{width:100%;background:var(--panel);color:var(--text);
border:1px solid var(--line2);border-radius:8px;padding:8px 10px;font:inherit;outline:none}
input[type=text]:focus,select:focus,textarea:focus{border-color:var(--accent)}
textarea{min-height:132px;resize:vertical;font-size:13px}
input[type=file]{width:100%;color:var(--sub);font-size:12px;padding:8px 0}
button{background:var(--accent);color:#06231f;border:0;border-radius:8px;
padding:9px 20px;font:inherit;font-weight:600;cursor:pointer}
button:disabled{opacity:.45;cursor:default}
button.ghost{background:transparent;color:var(--sub);border:1px solid var(--line2);font-weight:400}
.acts{display:flex;gap:10px;align-items:center;margin-top:14px}
pre{background:#0D1218;border:1px solid var(--line);border-radius:10px;padding:14px;
max-height:420px;overflow:auto;font-size:12.5px;line-height:1.55;white-space:pre-wrap;word-break:break-all}
.tag{display:inline-block;font-size:11px;color:var(--accent);border:1px solid var(--dim);
background:rgba(46,211,183,.08);border-radius:20px;padding:1px 9px;margin-left:6px}
.dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--sub);margin-right:6px}
.dot.on{background:var(--accent)}
a{color:var(--accent);text-decoration:none}
code{background:var(--panel);border-radius:4px;padding:1px 5px;font-size:12px}
</style></head><body><div class="wrap">
<h1>拾音成字 <i>· 本地 API</i><span class="tag">v1.0</span></h1>
<div class="sub">只在本机跑（127.0.0.1）。这个页面是自测用的，别关那个黑色控制台窗口，关了服务就停。</div>
<div class="row">
 <div class="card">
  <h2>① 上传素材 + 选功能</h2>
  <label>音频或视频文件（mp3 / wav / m4a / mp4 / mov / mkv …）</label>
  <input type="file" id="file" accept="audio/*,video/*">
  <div class="row">
   <div style="flex:1"><label>模型</label>
    <select id="model"><option value="tiny">tiny · 极速</option>
    <option value="base">base · 快速</option><option value="small">small · 均衡</option>
    <option value="medium" selected>medium · 高精度</option>
    <option value="large-v3">large-v3 · 最高精度</option></select></div>
   <div style="flex:1"><label>语言</label>
    <select id="lang"><option value="auto">自动识别</option><option value="zh">中文</option>
    <option value="en">英文</option><option value="ja">日语</option><option value="ko">韩语</option></select></div>
  </div>
  <label>文稿（只有“对轴”要用：把校对好的稿子贴进来）</label>
  <textarea id="text" placeholder="粘贴文稿全文……也可以留空，留空就只做转写"></textarea>
  <div class="acts">
   <button id="runT">转 写</button>
   <button id="runA" class="ghost">文 稿 对 轴</button>
   <button id="runS" class="ghost">只估时间轴</button>
  </div>
 </div>
 <div class="card" style="min-width:360px">
  <h2><span class="dot" id="dot"></span>服务状态</h2>
  <pre id="health" style="max-height:150px">读取中……</pre>
  <h2 style="margin-top:16px">返回</h2>
  <pre id="out" style="max-height:330px">还没跑。</pre>
  <div class="acts"><button id="dl" class="ghost" disabled>下载 SRT</button>
  <span class="sub" style="font-size:12px">接口文档：<a href="/openapi.json" target="_blank">/openapi.json</a></span></div>
 </div>
</div>
<div class="sub" style="margin-top:18px">命令行自测：
<code>curl -X POST http://127.0.0.1:__PORT__/v1/transcribe -F "file=@D:\素材\a.mp4" -F "model=medium"</code></div>
</div>
<script>
const $=id=>document.getElementById(id);
let last=null;
async function health(){
 try{const r=await fetch('/health');const j=await r.json();
  $('dot').className='dot'+(j.ok?' on':'');
  $('health').textContent='在线 '+j.uptime+'s\n'+(j.busy?('正在跑：'+j.current.task+' '+j.current.progress):'空闲')+
   '\n排队：'+j.queued+'　完成：'+j.done+'　失败：'+j.failed+
   '\n模型：'+(j.model_loaded||'未加载')+(j.model_device?('（'+j.model_device+'）'):'')+
   '\nToken：'+(j.token_required?'已开启':'未设置');
 }catch(e){$('dot').className='dot';$('health').textContent='连不上服务：'+e}
}
setInterval(health,4000);health();
function busy(b){['runT','runA','runS'].forEach(i=>$(i).disabled=b)}
async function call(url,form){
 busy(true);$('out').textContent='跑起来了，稍等……（模型首次加载要十几秒）';
 const t0=Date.now();
 try{
  const r=await fetch(url,{method:'POST',body:form});
  const ct=r.headers.get('content-type')||'';
  if(!r.ok){const j=await r.json().catch(()=>({error:'HTTP '+r.status}));throw new Error(j.error||('HTTP '+r.status))}
  if(ct.includes('json')){const j=await r.json();last=j.data;
   $('out').textContent='用时 '+((Date.now()-t0)/1000).toFixed(1)+'s\n'+JSON.stringify(j.data,null,2);
   $('dl').disabled=false;
  }else{const txt=await r.text();last=null;$('out').textContent=txt;$('dl').disabled=true}
 }catch(e){$('out').textContent='出错：'+e.message}
 finally{busy(false);health()}
}
function fd(extra){const f=new FormData();const file=$('file').files[0];
 if(file)f.append('file',file);f.append('model',$('model').value);f.append('language',$('lang').value);
 for(const k in extra)f.append(k,extra[k]);return f}
$('runT').onclick=()=>call('/v1/transcribe',fd({}));
$('runA').onclick=()=>{if(!$('text').value.trim()){alert('对轴要先贴文稿');return}
 call('/v1/align',fd({text:$('text').value}))};
$('runS').onclick=async()=>{const txt=$('text').value.trim();
 if(!txt){alert('先贴文稿');return}
 busy(true);
 try{const r=await fetch('/v1/script',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({text:txt,max_chars:16})});
  const j=await r.json();last=j.data;$('out').textContent=JSON.stringify(j.data,null,2);$('dl').disabled=false}
 catch(e){$('out').textContent='出错：'+e.message}finally{busy(false);health()}};
$('dl').onclick=async()=>{if(!last)return;
 const r=await fetch('/v1/script',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({text:($('text').value||''),format:'srt'})});
 const blob=await r.blob();const a=document.createElement('a');
 a.href=URL.createObjectURL(blob);a.download='字幕.srt';a.click()};
</script></body></html>
"""