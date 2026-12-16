# -*- coding: utf-8 -*-
"""按需安装 GPU 加速组件（CUDA 版 torch）。

流程拆成四段，每段都有可观测状态：
  1) 解析 —— ``pip install --dry-run --report -`` 拿到全部 wheel 的直达地址与体积
  2) 下载 —— requests 逐个下到 ``runtime\\gpu_cache``；支持 Range 续传、超时、重试、实时进度
  3) 安装 —— ``pip install --no-index --find-links <本地缓存>``，不再联网，只看解压进度
  4) 校验 —— 独立进程 import torch，确认 CUDA 真的可用

关键约束：**本进程永不 import torch**。一旦 import，``torch\\lib\\*.dll`` 就被锁住，
之后再让 pip 覆盖这些文件必然报“另一个程序正在使用此文件”。所有 torch 探测都走子进程。
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional
from urllib.parse import unquote, urlparse

from PySide6.QtCore import QThread, Signal

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / "runtime" / "python" / "python.exe"
# GPU 组件装在独立目录：卸载 = 删掉这个文件夹，不碰 site-packages，零残留。
TARGET_DIR = ROOT / "runtime" / "gpu"
MIN_FREE = 10 * 1024 ** 3          # 安装 + 解压至少留 10 GB
CACHE_DIR = ROOT / "runtime" / "gpu_cache"
LOG_FILE = ROOT / "logs" / "gpu_install.log"
PENDING_FILE = ROOT / "runtime" / "gpu_pending_delete.txt"

DEFAULT_PROFILE = "cu128"

try:
    from .gpu_profile import PROFILES
except Exception:  # pragma: no cover - 直接运行单文件时
    from gpu_profile import PROFILES

CONNECT_TIMEOUT = 15               # 建连超时
READ_TIMEOUT = 8                   # 单次读超时：卡住 8 秒就回来看看是否要取消/切线
STALL_SECONDS = 90                 # 连续无数据/无输出多久算卡死
RECONNECT_SECONDS = 20             # 20 秒一个字节都没来就主动重连（不必等到 90 秒）
TRIES = 3                          # 单个文件重试次数
INSTALL_STALL = 300                # 安装阶段连续无输出多久算卡死

# 下载线路：同一个 wheel 在几个站点都有，实测速度差别很大（官方 R2 常被限速）。
# 名字、主机、以及该主机上 torch 目录的路径前缀（{tag} 会替换成 cu128 / cu118）。
SOURCE_HOSTS = [
    ("官方主站", "https://download.pytorch.org", "/whl/{tag}"),
    ("上海交大", "https://mirror.sjtu.edu.cn", "/pytorch-wheels/{tag}"),
    ("官方 R2", "https://download-r2.pytorch.org", "/whl/{tag}"),
    ("阿里云", "https://mirrors.aliyun.com", "/pytorch-wheels/{tag}"),
]
AUTO_PROBE_SECONDS = 2.5           # 自动选线时每条线路最多试这么久
PROBE_MAX_BYTES = 3 * 1024 ** 2

# Windows 上 torch 的依赖只有这几个纯 Python 包（nvidia-* / triton 都是 Linux only，
# 从 PyPI 的 Requires-Dist 核对过）。它们不与 CUDA 版本绑定，从 PyPI 镜像解析最快。
DEP_SPECS = [
    "filelock", "typing-extensions>=4.10.0", "sympy>=1.13.3",
    "networkx", "jinja2", "fsspec", "setuptools",
]
PYPI_INDEXES = [
    ("清华 PyPI", "https://pypi.tuna.tsinghua.edu.cn/simple"),
    ("阿里云 PyPI", "https://mirrors.aliyun.com/pypi/simple"),
]


def sources_for(tag: str) -> list:
    """某套组件（cu128 / cu118）在各站点上的目录。"""
    tag = tag or "cu128"
    return [(n, h, p.format(tag=tag)) for n, h, p in SOURCE_HOSTS]


# ----------------------------------------------------------------- 工具
def _no_window() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def log(text: str):
    """GPU 安装专用日志，和主日志分开，失败时可直接打开排查。"""
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text.rstrip()}\n")
    except Exception:
        pass


def fmt_bytes(n: float) -> str:
    n = max(0.0, float(n or 0))
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} GB"


def fmt_speed(bps: float) -> str:
    bps = max(0.0, float(bps or 0))
    if bps >= 1024 ** 2:
        return f"{bps / 1024 ** 2:.1f} MB/s"
    if bps >= 1024:
        return f"{bps / 1024:.0f} KB/s"
    return f"{bps:.0f} B/s"


def fmt_eta(sec: float) -> str:
    sec = int(max(0, sec or 0))
    if sec >= 3600:
        return f"{sec // 3600} 小时 {sec % 3600 // 60} 分"
    if sec >= 60:
        return f"{sec // 60} 分 {sec % 60} 秒"
    return f"{sec} 秒"


_NAME_CACHE = {"t": 0.0, "v": None}   # 显卡名缓存：刷新页面时别反复起子进程


def nvidia_name() -> str:
    """不依赖 torch，直接问显卡驱动（结果缓存 10 秒）。"""
    now = time.time()
    if _NAME_CACHE["v"] is not None and now - _NAME_CACHE["t"] < 10:
        return _NAME_CACHE["v"]
    candidates = []
    which = shutil.which("nvidia-smi")
    if which:
        candidates.append(which)
    candidates.append(str(Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
                        / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe"))
    candidates.append(r"C:\Windows\System32\nvidia-smi.exe")
    for exe in candidates:
        try:
            if not Path(exe).exists():
                continue
            p = subprocess.run(
                [exe, "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=8, creationflags=_no_window())
            if p.returncode == 0 and p.stdout.strip():
                name = p.stdout.strip().splitlines()[0].strip()
                _NAME_CACHE["t"] = time.time()
                _NAME_CACHE["v"] = name
                return name
        except Exception:
            continue
    # 查不到也缓存，避免每次刷新都白等三四次子进程超时
    _NAME_CACHE["t"] = time.time()
    _NAME_CACHE["v"] = ""
    return ""


def torch_installed() -> bool:
    """只看包在不在，绝不真的 import（import 会锁住 DLL）。

    优先看独立目录：组件装在 runtime\\gpu，当前进程可能还没把它加进 sys.path
    （装完未重启），所以不能只靠 find_spec。
    """
    if (TARGET_DIR / "torch" / "__init__.py").exists():
        return True
    try:
        import importlib.util

        return importlib.util.find_spec("torch") is not None
    except Exception:
        return False


_STATE_CACHE = {"t": 0.0, "data": None}


PROFILE_JSON = TARGET_DIR / "profile.json"


def _boot_prefix() -> str:
    """子进程用的注入片段：把 runtime\\gpu 前置进 sys.path，并注册 DLL 目录。

    必须和 app\\run.py 的 _bootstrap_gpu() 保持一致——校验环境要和真实运行环境相同，
    否则校验结果没有意义。
    """
    return "\n".join([
        "import os, sys, glob",
        f"root = r'{TARGET_DIR}'",
        "if os.path.isdir(os.path.join(root, 'torch')):",
        "    sys.path.insert(0, root)",
        "    for p in glob.glob(os.path.join(root, 'nvidia', '*', 'bin')):",
        "        if os.path.isdir(p):",
        "            try: os.add_dll_directory(p)",
        "            except OSError: pass",
        "    lib = os.path.join(root, 'torch', 'lib')",
        "    if os.path.isdir(lib):",
        "        try: os.add_dll_directory(lib)",
        "        except OSError: pass",
    ])


def write_profile(tag: str, device: str = "") -> None:
    """记下装的是哪一套（cu128 / cu118），供设置页回显。"""
    try:
        TARGET_DIR.mkdir(parents=True, exist_ok=True)
        data = {"profile": tag, "device": device, "torch": PROFILES.get(tag, {}).get("torch", ""),
                "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        PROFILE_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        # 装成功了，说明用户不是要卸载，清掉可能残留的删除标记
        try:
            PENDING_FILE.unlink()
        except OSError:
            pass
    except Exception as e:
        log(f"写 profile.json 失败：{e}")


def read_profile() -> dict:
    try:
        if PROFILE_JSON.is_file():
            return json.loads(PROFILE_JSON.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        pass
    return {}


def gpu_dir_size() -> int:
    """runtime\\gpu 占了多少字节（卸载确认要用）。"""
    total = 0
    if not TARGET_DIR.is_dir():
        return 0
    for dirpath, _dirnames, filenames in os.walk(str(TARGET_DIR)):
        for fn in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, fn))
            except OSError:
                pass
    return total


def torch_state(deep: bool = True, force: bool = False) -> dict:
    """返回 {'installed','cuda','name','version'}；deep=True 时用子进程实测 CUDA。

    结果缓存 60 秒，避免每次进设置页都起子进程。
    """
    now = time.time()
    if not force and _STATE_CACHE["data"] and now - _STATE_CACHE["t"] < 60:
        return _STATE_CACHE["data"]
    gpu = nvidia_name()
    installed = torch_installed()
    prof = read_profile()
    state = {"installed": installed, "cuda": False, "name": gpu, "version": "",
             "profile": prof.get("profile", ""), "pending": PENDING_FILE.is_file()}
    if installed:
        state["version"] = prof.get("torch", "")
        if not state["version"]:
            try:
                from importlib.metadata import version

                state["version"] = "torch " + version("torch")
            except Exception:
                pass
        # 便宜的判据：有没有 cublas/cudnn 这批 CUDA 运行库（独立目录优先）
        lib_dirs = [TARGET_DIR / "torch" / "lib",
                    Path(PY).parent / "Lib" / "site-packages" / "torch" / "lib"]
        has_cuda_lib = False
        for d in lib_dirs:
            if glob.glob(str(d / "cublas64_*.dll")) or glob.glob(str(d / "cudnn64_*.dll")):
                has_cuda_lib = True
                break
        state["cuda"] = bool(has_cuda_lib and gpu)
        if deep and has_cuda_lib and gpu:
            try:
                p = subprocess.run(
                    [str(PY), "-c",
                     _boot_prefix() + "\nimport torch\nprint(torch.cuda.is_available())"],
                    cwd=str(ROOT), capture_output=True, text=True, timeout=120,
                    creationflags=_no_window())
                state["cuda"] = p.returncode == 0 and p.stdout.strip().lower().endswith("true")
            except Exception:
                pass
    _STATE_CACHE.update({"t": now, "data": state})
    return state


def torch_cuda_ready() -> bool:
    """兼容旧调用点：是否真的能用 GPU。"""
    return bool(torch_state(deep=False).get("cuda"))


def torch_loaded_here() -> bool:
    """本进程是否已经把 torch 加载进来（加载了就不能覆盖安装）。"""
    return "torch" in sys.modules


def other_instances() -> list:
    """其它正在运行的「拾音成字」窗口进程。

    只认主程序（run.py / 拾音成字.exe），排除本进程及其父进程链——
    否则 pip 子进程会被误判成“另一个实例”。
    """
    found = []
    try:
        import psutil

        me = psutil.Process(os.getpid())
        mine = {me.pid}
        try:
            mine |= {a.pid for a in me.parents()}
        except Exception:
            pass
        target = {str(PY).lower(), str(PY.with_name("pythonw.exe")).lower()}
        for p in psutil.process_iter(["pid", "name", "exe", "cmdline"]):
            try:
                if p.info["pid"] in mine:
                    continue
                exe = (p.info.get("exe") or "").lower()
                if exe not in target:
                    continue
                cmd = " ".join(p.info.get("cmdline") or []).lower()
                if "run.py" in cmd or "launcher.py" in cmd or "拾音成字.exe" in cmd:
                    found.append(p.info["pid"])
            except Exception:
                continue
    except Exception:
        pass
    return found


def cache_size() -> int:
    if not CACHE_DIR.is_dir():
        return 0
    total = 0
    try:
        for p in CACHE_DIR.iterdir():
            if p.is_file() and not p.name.endswith(".part"):
                total += p.stat().st_size
    except OSError:
        pass
    return total


def clear_cache(keep_parts: bool = False):
    """清掉已下载的 wheel（取消时可选保留 .part 以便续传）。"""
    if not CACHE_DIR.is_dir():
        return
    for p in CACHE_DIR.iterdir():
        try:
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif keep_parts and p.name.endswith(".part"):
                continue
            else:
                p.unlink()
        except OSError:
            pass


# ----------------------------------------------------------------- 下载线路
def _alive_proxy(url: str) -> bool:
    """本机代理端口是不是真的有人监听。"""
    try:
        u = urlparse(url if "://" in url else "http://" + url)
        host = u.hostname or "127.0.0.1"
        port = u.port or 8080
        import socket

        with socket.create_connection((host, port), timeout=1.0):
            return True
    except Exception:
        return False


PROXY_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy")


def pip_env() -> dict:
    """pip 子进程用的环境变量。

    系统里常残留 HTTP_PROXY=http://127.0.0.1:xxxx（加速器/梯子留下的），
    代理没开时 pip 会直接 10061 拒绝连接，最后表现成"找不到 torch 版本"。
    这里只在本机地址连不上时把它剥掉，确实需要代理的环境不受影响。
    """
    env = dict(os.environ)
    for key in PROXY_KEYS:
        val = env.get(key)
        if not val:
            continue
        try:
            host = (urlparse(val if "://" in val else "http://" + val).hostname or "").lower()
        except Exception:
            host = ""
        if host in ("127.0.0.1", "localhost", "::1") and not _alive_proxy(val):
            env.pop(key, None)
            log(f"本机代理 {val} 没在运行，本次安装不走代理")
    return env


def use_env_proxy() -> bool:
    """requests 要不要信系统代理（同理：本机代理死了就别用）。"""
    for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        val = os.environ.get(key)
        if val:
            try:
                host = (urlparse(val if "://" in val else "http://" + val).hostname or "").lower()
            except Exception:
                host = ""
            if host in ("127.0.0.1", "localhost", "::1") and not _alive_proxy(val):
                return False
            return True
    return False


def source_candidates(url: str, tag: str = "cu128") -> list:
    """把 pip 给的一个下载地址展开成多条线路的候选地址。

    只对 torch 的大文件做替换（占全部流量的 99%）；依赖包体积很小，
    原样走 pip 给的地址，避免镜像上根本没有这些小包。
    """
    marker = ""
    for m in (f"/whl/{tag}/", f"/pytorch-wheels/{tag}/"):
        if m in url:
            marker = m
            break
    if not marker:
        return [("默认", url)]
    tail = url.split(marker, 1)[1]
    return [(name, f"{host}{prefix}/{tail}") for name, host, prefix in sources_for(tag)]


def probe_sources(session, url: str, tag: str = "cu128") -> list:
    """并发试探每条线路，返回 [(name, url, MB/s)]，按实测速度从快到慢。"""
    import requests

    cands = source_candidates(url, tag)
    if len(cands) == 1:
        return [(cands[0][0], cands[0][1], 0.0)]

    def one(item):
        name, u = item
        # 每条线路用自己的连接，不跟下载共用会话，避免测速把连接池弄脏
        s = requests.Session()
        s.headers.update({"User-Agent": "ShiYinChengZi/2.0", "Connection": "close"})
        t0 = time.time()
        got = 0
        try:
            r = s.get(u, stream=True, timeout=(6, 12),
                      headers={"Range": f"bytes=0-{PROBE_MAX_BYTES - 1}"})
            if r.status_code not in (200, 206):
                r.close()
                return (name, u, 0.0)
            for c in r.iter_content(256 * 1024):
                got += len(c)
                if got >= PROBE_MAX_BYTES or time.time() - t0 >= AUTO_PROBE_SECONDS:
                    break
            r.close()
        except Exception:
            return (name, u, 0.0)
        finally:
            try:
                s.close()
            except Exception:
                pass
        dt = max(0.05, time.time() - t0)
        return (name, u, got / dt / 1024 / 1024)

    out = []
    try:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=len(cands)) as ex:
            out = list(ex.map(one, cands))
    except Exception as e:
        log(f"测速线程出错，按默认顺序下载：{e}")
        out = [(n, u, 0.0) for n, u in cands]
    out.sort(key=lambda x: -x[2])
    log("线路测速：" + "，".join(f"{n}={s:.2f}MB/s" for n, _, s in out))
    return out


# ----------------------------------------------------------------- 下载器
class _Cancelled(Exception):
    pass


class _Switched(Exception):
    """用户手动切线，当前连接作废但进度保留。"""
    pass


class GpuInstallWorker(QThread):
    """下载 + 安装 CUDA 版 torch。

    信号：
      stage(key, text)   阶段与状态文案，key ∈ plan/download/install/verify/done
      progress(dict)     进度快照（pct/got/total/speed/eta/text/done_files/total_files）
      logline(str)       一行原始输出（仅写日志，不刷界面）
      done(ok, msg)      结束
    """
    stage = Signal(str, str)
    progress = Signal(object)
    logline = Signal(str)
    done = Signal(bool, str)

    def __init__(self, parent=None, profile: str = DEFAULT_PROFILE):
        super().__init__(parent)
        pid = profile if profile in PROFILES else DEFAULT_PROFILE
        prof = PROFILES[pid]
        self.profile = pid                  # cu128 / cu118
        self.tag = pid                      # 镜像目录名与 profile 同名
        self.spec = prof["torch"]
        self.index = prof["index"]
        self._stop = False
        self._proc: Optional[subprocess.Popen] = None
        self._sizes: dict = {}
        self._total = 0
        self._saved = 0
        self._cur = 0
        self._last_t = time.time()
        self._last_bytes = 0
        self._speed = 0.0
        self._last_emit = 0.0
        # ---- 线路
        self._sources: list = []        # [(name, url, mbps)]，自动测速后填充
        self._src = 0                   # 当前线路下标
        self._switch_to: Optional[int] = None   # 用户点了别的线路
        self._pending: Optional[int] = None     # 已点、还没生效的线路（界面勾选跟着它走）

    # ---------------------------------------------------------- 线路
    def source_list(self) -> list:
        """给界面用：[(name, url, mbps)]；还没测速时用静态列表占位。"""
        if self._sources:
            return list(self._sources)
        return [(n, "", 0.0) for n, _h, _p in sources_for(self.tag)]

    def cur_source(self) -> str:
        idx = self._pending if self._pending is not None else self._src
        if 0 <= idx < len(self._sources):
            return self._sources[idx][0]
        return ""

    def switch_source(self, idx: int):
        """手动切到第 idx 条线路。下载线程会在下一个数据块处断开重连续传。"""
        idx = max(0, int(idx))
        self._pending = idx
        self._switch_to = idx

    def _apply_switch(self) -> bool:
        """有切换请求就换线路，返回是否换过。"""
        if self._switch_to is None or not self._sources:
            return False
        idx = self._switch_to % len(self._sources)
        self._switch_to = None
        self._pending = None
        if idx == self._src:
            return False
        self._src = idx
        name = self._sources[idx][0]
        log(f"手动切换线路 → {name}")
        self.stage.emit("download", f"已切到「{name}」，正在续传…")
        self._emit("download", f"已切到「{name}」")
        return True

    def _rotate_source(self):
        """当前线路出错太多次，自动轮到下一条。"""
        if len(self._sources) < 2:
            return
        self._src = (self._src + 1) % len(self._sources)
        name = self._sources[self._src][0]
        log(f"自动切换线路 → {name}")
        self.stage.emit("download", f"这条线路不通，自动换到「{name}」…")

    # ---------------------------------------------------------- 控制
    def cancel(self):
        self._stop = True
        self._kill_proc()

    def _check(self):
        if self._stop:
            raise _Cancelled()

    def _sleep(self, seconds: float):
        t0 = time.time()
        while time.time() - t0 < seconds:
            self._check()
            time.sleep(0.15)

    def _kill_proc(self):
        p = self._proc
        if p is None or p.poll() is not None:
            return
        try:
            import psutil

            proc = psutil.Process(p.pid)
            for child in proc.children(recursive=True):
                try:
                    child.kill()
                except Exception:
                    pass
            proc.kill()
        except Exception:
            try:
                p.kill()
            except Exception:
                pass

    # ---------------------------------------------------------- 进度
    def _emit(self, stage_key: str, text: str = "", pct: Optional[int] = None,
              done_files: int = 0, total_files: int = 0):
        now = time.time()
        dt = max(0.01, now - self._last_t)
        got = self._saved + self._cur
        if now - self._last_t >= 0.2:
            self._speed = max(0.0, (got - self._last_bytes) / dt)
            self._last_t = now
            self._last_bytes = got
        if pct is None:
            pct = int(min(100, got * 100 / self._total)) if self._total else 0
        eta = (self._total - got) / self._speed if self._speed > 0 and self._total else 0
        if now - self._last_emit < 0.15 and stage_key == "download":
            return
        self._last_emit = now
        self.progress.emit({
            "stage": stage_key, "pct": int(max(0, min(100, pct))),
            "got": got, "total": self._total, "speed": self._speed, "eta": eta,
            "text": text, "done_files": done_files, "total_files": total_files,
            "src": self.cur_source(),
        })

    # ---------------------------------------------------------- 阶段 1：解析清单
    def _index_candidates(self) -> list:
        """解析清单用的索引，按实测速度排序。

        实测（2026-12-15，无代理）：官方索引拿 torch 的 metadata 约 5 秒；
        上海交大镜像能下载（3 MB/s），但作为 pip 索引解析极慢（超过 150 秒
        没有返回，因为它没提供 PEP 658 的 .metadata），所以只作兜底。
        慢的源留在 SOURCE_HOSTS 里当下载直链用，不影响这里。
        """
        return [
            ("官方主站", self.index),
            ("上海交大镜像", f"https://mirror.sjtu.edu.cn/pytorch-wheels/{self.tag}"),
        ]

    def _dry_plan(self, specs: list, indexes: list, no_deps: bool, report: Path,
                  timeout: int, label: str) -> list:
        """跑一次 pip --dry-run --report，返回组件直链列表；全部失败则抛出最后的错误。"""
        last = ""
        for name, index in indexes:
            try:
                report.unlink()
            except OSError:
                pass
            self.stage.emit("plan", f"正在从{name}解析{label}…")
            cmd = [str(PY), "-m", "pip", "install", "--dry-run", "--ignore-installed",
                   "--no-cache-dir", "--disable-pip-version-check", "--progress-bar", "off",
                   "--timeout", "15", "--retries", "1"]
            if no_deps:
                cmd.append("--no-deps")
            cmd += ["--index-url", index, "--report", str(report)] + list(specs)
            log(f"解析{label}：{specs} @ {index}")
            try:
                p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", timeout=timeout,
                                   env=pip_env(), creationflags=_no_window())
            except subprocess.TimeoutExpired:
                last = f"{name}：连接超时（{timeout} 秒没回）"
                log(last)
                continue
            out = p.stdout or ""
            log("pip --dry-run 输出：\n" + out + "\n" + (p.stderr or ""))
            if p.returncode == 0 and report.is_file():
                try:
                    data = json.loads(report.read_text(encoding="utf-8", errors="replace"))
                except Exception as e:
                    last = f"{name}：清单格式异常（{e}）"
                    continue
                rows = []
                for item in data.get("install", []):
                    url = ((item.get("download_info") or {}).get("url")) or ""
                    if url:
                        rows.append(url)
                if rows:
                    return rows
                last = f"{name}：没有返回可用组件"
                continue
            tail = ((p.stderr or "") + out).strip()
            last = f"{name}：{(tail[-300:] or ('退出码 %d' % p.returncode))}"
        raise RuntimeError(last or f"{label}解析失败")

    def _wheel_name(self) -> str:
        """torch 主组件在这套 CUDA 下的 wheel 文件名（Windows / 当前解释器版本）。"""
        ver = self.spec.split("==", 1)[-1].strip()
        py = f"cp{sys.version_info.major}{sys.version_info.minor}"
        return f"torch-{ver}+{self.tag}-{py}-{py}-win_amd64.whl"

    def _torch_url(self) -> str:
        """直接在各镜像上按文件名探测 torch 主组件，不经过 pip 的依赖解析。

        为什么不用 pip 解析：2.4.1 这类老版本官方没提供 PEP 658 的 .metadata
        （实测 403），而 pip 的 --report 必须拿到包的 metadata，于是它只能把
        2.7 GB 整包下载下来读依赖 —— 实测卡满 180 秒，用户只看到「正在解析」。
        文件名和平台是确定的，拼出来 HEAD 一下只要几秒。
        """
        import requests

        name = self._wheel_name()
        quoted = name.replace("+", "%2B")
        for src_name, host, prefix in sources_for(self.tag):
            url = f"{host}{prefix}/{quoted}"
            try:
                h = requests.head(url, allow_redirects=True,
                                  timeout=(CONNECT_TIMEOUT, 30))
            except Exception as e:
                log(f"探测主组件 {src_name}：{type(e).__name__}")
                continue
            if h.status_code == 200:
                size = int(h.headers.get("Content-Length") or 0)
                log(f"主组件命中 {src_name}：{url}（{fmt_bytes(size) if size else '体积未知'}）")
                return url
            log(f"探测主组件 {src_name}：HTTP {h.status_code}")
        return ""

    def _plan(self) -> list:
        self.stage.emit("plan", "正在解析下载清单…")
        self._emit("plan", "正在解析下载清单…", pct=1)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        report = CACHE_DIR / "_report.json"

        # 主包：直接拼文件名探测（见 _torch_url 的说明）。
        main, main_err = [], ""
        try:
            u = self._torch_url()
        except Exception as e:
            u = ""
            log(f"探测主组件异常：{e}")
        if u:
            main = [u]
        else:
            self.stage.emit("plan", "按文件名没找到，改用 pip 解析（会慢一些）…")
            try:
                main = self._full_plan(report)
            except RuntimeError as e:
                main, main_err = [], str(e)
            except Exception as e:
                main, main_err = [], f"{type(e).__name__}: {e}"
            if not main:
                main_err = main_err or "没有镜像上有 " + self._wheel_name()

        # 依赖包：Windows 上就是 DEP_SPECS 这几个纯 Python 包，走 PyPI 镜像
        # （都有 .metadata，含 mpmath / MarkupSafe 一并解析），几秒完成。
        deps = []
        if main:
            try:
                deps = self._dry_plan(list(DEP_SPECS), [(n, u) for n, u in PYPI_INDEXES],
                                      False, report, 90, "依赖包")
            except RuntimeError as e:
                log("依赖包解析失败：" + str(e))
                deps = []

        try:
            report.unlink()
        except OSError:
            pass

        urls, seen = [], set()
        for u in list(main) + list(deps):
            key = unquote(Path(urlparse(u).path).name).lower()
            if key and key not in seen:
                seen.add(key)
                urls.append(u)

        if not any(Path(urlparse(u).path).name.lower().startswith("torch-") for u in urls):
            low = (main_err or "").lower()
            hint = ""
            if "10061" in main_err or "connectionerror" in low or "proxy" in low:
                hint = ("\n\n提示：系统里残留了代理设置（HTTP_PROXY / HTTPS_PROXY），"
                        "但代理程序没在运行。关掉代理软件或换个网络再试。")
            elif "timed out" in low or "超时" in main_err:
                hint = "\n\n提示：下载源没连上，请检查网络或代理设置后重试。"
            raise RuntimeError("没拿到 torch 主组件：\n" + (main_err or "清单为空") + hint)
        return urls

    def _full_plan(self, report: Path) -> list:
        """兜底：整体解析（含依赖），慢但最保险。"""
        try:
            return self._dry_plan([self.spec], self._index_candidates(), False,
                                  report, 600, "主组件（完整）")
        except RuntimeError as e:
            log("完整解析也失败：" + str(e))
            return []

    # ---------------------------------------------------------- 阶段 2：下载
    def _head_sizes(self, session, urls: list):
        self.stage.emit("plan", f"共 {len(urls)} 个组件，正在获取体积…")
        total = 0
        for url in urls:
            self._check()
            try:
                h = session.head(url, allow_redirects=True,
                                 timeout=(CONNECT_TIMEOUT, 30))
                size = int(h.headers.get("Content-Length") or 0)
            except Exception:
                size = 0
            self._sizes[url] = size
            total += size
            if total:
                self._total = total
                self._emit("plan", f"正在获取体积… {fmt_bytes(total)}", pct=1)
        if not total:
            self._total = 0

    def _download_all(self, session, urls: list):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        total_files = len(urls)

        # 自动选线：拿最大的那个文件试各条线路 2.5 秒，按实测速度排序
        big = ""
        big_size = 0
        for url in urls:
            name = unquote(Path(urlparse(url).path).name)
            dest = CACHE_DIR / name
            need = self._sizes.get(url, 0)
            if need > big_size and not (dest.exists() and dest.stat().st_size == need):
                big, big_size = url, need
        if big and any(m in big for m in (f"/whl/{self.tag}/", f"/pytorch-wheels/{self.tag}/")):
            self.stage.emit("download", "正在测速，挑最快的下载线路…")
            self._sources = probe_sources(session, big, self.tag)
            self._src = 0
            best = self._sources[0]
            self.stage.emit("download",
                            f"已选最快线路「{best[0]}」，开始下载（速度以进度条为准）")

        for idx, url in enumerate(urls, 1):
            self._check()
            name = unquote(Path(urlparse(url).path).name)
            dest = CACHE_DIR / name
            need = self._sizes.get(url, 0)
            if dest.exists() and need and dest.stat().st_size == need:
                self._saved += need
                self._emit("download", f"已存在，跳过 {name}", done_files=idx,
                           total_files=total_files)
                continue
            self._cur = 0
            self._download_one(session, url, dest, name)
            self._saved += self._cur
            self._cur = 0
            self._emit("download", f"已下载 {idx}/{total_files} 个组件", done_files=idx,
                       total_files=total_files)

    def _download_one(self, session, url: str, dest: Path, name: str):
        need = self._sizes.get(url, 0)
        part = Path(str(dest) + ".part")
        cands = source_candidates(url, self.tag)
        # 有测速结果就按快的优先，否则按 sources_for 顺序
        if self._sources:
            rank = {n: i for i, (n, _u, _s) in enumerate(self._sources)}
            cands.sort(key=lambda c: rank.get(c[0], 99))
        order = [c[0] for c in cands]
        url_of = dict(cands)
        idx = self._src if self._src < len(order) else 0
        strikes = 0
        total_tries = 0
        last = None
        while True:
            self._check()
            if self._switch_to is not None:
                self._apply_switch()
                idx = self._src % len(order)
                strikes = 0
            src_name = order[idx]
            src_url = url_of.get(src_name, url)
            try:
                have = part.stat().st_size if part.exists() else 0
                if need and have > need:
                    have = 0
                # 已经下满：直接落盘校验，绝不再发 Range（否则服务器回 416）
                if need and have == need:
                    self._cur = have
                    self._finish(part, dest, name, need)
                    return
                headers = {"Range": f"bytes={have}-"} if have else {}
                self._cur = have
                with session.get(src_url, stream=True, headers=headers,
                                 timeout=(CONNECT_TIMEOUT, READ_TIMEOUT)) as r:
                    if have and r.status_code == 206:
                        mode = "ab"
                    elif have and r.status_code == 200:
                        # 这条线路不吃 Range，续传会从头来，宁可不换
                        raise IOError("该线路不支持断点续传")
                    elif r.status_code == 416:
                        # 服务器说范围越界：part 其实已经完整，按完整处理
                        if need and have >= need:
                            self._cur = have
                            self._finish(part, dest, name, need)
                            return
                        part.unlink(missing_ok=True)
                        raise IOError("续传位置无效，已重下该文件")
                    else:
                        r.raise_for_status()
                        have = 0
                        self._cur = 0
                        mode = "wb"
                    r.raise_for_status()
                    got = have
                    last_data = time.time()
                    with open(part, mode) as f:
                        # 自己读裸流而不是 iter_content：这样读超时不会直接判失败，
                        # 还能每秒检查一次“取消/切换线路”，卡住时也能立刻切线。
                        while True:
                            self._check()
                            if self._switch_to is not None:
                                raise _Switched()
                            try:
                                chunk = r.raw.read(256 * 1024, decode_content=True)
                            except Exception as e:
                                if ("imeout" in type(e).__name__
                                        or "timed out" in str(e).lower()):
                                    chunk = b""
                                else:
                                    raise
                            if not chunk:
                                # 流读完时 raw.read() 也返回空，必须和"真的卡住"分开，
                                # 否则每下完一个文件都要白等 20 秒才判"重连"。
                                if need and got >= need:
                                    break
                                closed = False
                                try:
                                    closed = bool(r.raw.isclosed())
                                except Exception:
                                    closed = False
                                if closed:
                                    break
                                idle = time.time() - last_data
                                if idle > STALL_SECONDS:
                                    raise IOError("连接卡住超过 90 秒")
                                if idle > RECONNECT_SECONDS:
                                    raise IOError(f"{int(idle)} 秒没有数据，重连")
                                continue
                            f.write(chunk)
                            got += len(chunk)
                            self._cur = got
                            last_data = time.time()
                            self._emit("download", f"正在下载 {name}",
                                       done_files=0, total_files=0)
                if need and got != need:
                    raise IOError(f"只下到 {fmt_bytes(got)}，应为 {fmt_bytes(need)}")
                self._finish(part, dest, name, need)
                return
            except _Switched:
                continue                      # 回到循环顶部应用切换，从当前字节继续
            except _Cancelled:
                raise
            except Exception as e:
                last = e
                strikes += 1
                total_tries += 1
                msg = f"下载出错（{name} · {src_name}，第 {strikes}/{TRIES} 次）：{e}"
                log(msg)
                self.logline.emit(msg)
                if total_tries >= TRIES * max(2, len(order)):
                    raise RuntimeError(f"{name} 下载失败：{last}")
                if strikes >= TRIES and len(order) > 1:
                    self._rotate_source()
                    idx = self._src % len(order)
                    strikes = 0
                    self._sleep(1.0)
                    continue
                if strikes >= TRIES:
                    raise RuntimeError(f"{name} 下载失败：{last}")
                self.stage.emit("download", f"{name} 中断，正在重试…")
                self._sleep(2 * strikes)

    def _finish(self, part: Path, dest: Path, name: str, need: int):
        """把 .part 收成正式文件，并做一次完整性校验（wheel 就是 zip）。"""
        self.stage.emit("download", f"正在校验 {name} 的完整性…")
        if not self._looks_valid(part):
            log(f"{name} 完整性校验失败，删除重下")
            try:
                part.unlink()
            except OSError:
                pass
            raise IOError(f"{name} 文件损坏，已删除，重新下载")
        os.replace(part, dest)
        log(f"{name} 下载完成（{fmt_bytes(need or dest.stat().st_size)}）")

    @staticmethod
    def _looks_valid(path: Path) -> bool:
        """wheel 本质是 zip：逐条校验 CRC，能发现拼接/中断造成的损坏。"""
        import zipfile

        try:
            with zipfile.ZipFile(path) as z:
                bad = z.testzip()
            return bad is None
        except Exception as e:
            log(f"校验 {path.name} 出错：{e}")
            return False

    # ---------------------------------------------------------- 阶段 3：安装
    def _install(self, total_files: int):
        self.stage.emit("install", "正在安装组件（不联网，仅解压）…")
        release_dll_handles()
        # 只有"换到另一套"才清空旧目录；重装同一套就原地覆盖，
        # 免得安装中途失败时连原来能用的组件也一起没了。
        old_tag = read_profile().get("profile", "")
        if TARGET_DIR.is_dir() and old_tag != self.profile:
            try:
                items = list(TARGET_DIR.iterdir())
            except OSError:
                items = []
            if items:
                self.stage.emit("install", "正在清理旧的组件目录…")
                for it in items:
                    try:
                        if it.is_dir():
                            _force_rmtree(it)
                        else:
                            it.unlink()
                    except Exception as e:
                        log(f"清理 {it} 失败：{e}")
                        raise RuntimeError("组件目录被占用，请关闭软件重新打开后再安装。")
        # --target：全部解到 runtime\gpu，不动 site-packages。
        # --ignore-installed：site-packages 里若已有 CPU 版 torch，pip 会以为"已满足"而跳过。
        TARGET_DIR.mkdir(parents=True, exist_ok=True)
        cmd = [str(PY), "-m", "pip", "install", "--no-index",
               "--find-links", str(CACHE_DIR), "--no-cache-dir",
               "--disable-pip-version-check", "--ignore-installed", "--upgrade",
               "--no-warn-script-location", "--target", str(TARGET_DIR), self.spec]
        env = pip_env()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONPATH"] = str(ROOT)
        self._proc = subprocess.Popen(
            cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            creationflags=_no_window())
        assert self._proc.stdout is not None

        state = {"last": time.time(), "done": 0}
        stop_flag = {"run": True}

        def watchdog():
            while stop_flag["run"]:
                time.sleep(3)
                if self._stop:
                    self._kill_proc()
                    return
                if time.time() - state["last"] > INSTALL_STALL:
                    log("安装阶段超过 300 秒无输出，判定卡死，已终止")
                    self._kill_proc()
                    return

        th = threading.Thread(target=watchdog, daemon=True)
        th.start()
        tail = []
        try:
            for line in self._proc.stdout:
                line = line.rstrip()
                if not line:
                    continue
                state["last"] = time.time()
                tail.append(line)
                tail = tail[-10:]
                log(line)
                self.logline.emit(line)
                low = line.lower()
                if low.startswith("processing ") or "installing collected packages" in low:
                    state["done"] += 1
                    pct = 92 + int(min(7, 7 * state["done"] / max(1, total_files)))
                    self._emit("install", f"正在安装 {state['done']}/{total_files} 个组件",
                               pct=pct, done_files=state["done"], total_files=total_files)
            code = self._proc.wait()
        finally:
            stop_flag["run"] = False
        if self._stop:
            raise _Cancelled()
        if code != 0:
            detail = ""
            for line in reversed(tail):
                if line.upper().startswith("ERROR") or "denied" in line.lower():
                    detail = line
                    break
            raise RuntimeError("安装失败：" + (detail or (tail[-1] if tail else f"退出码 {code}")))

    # ---------------------------------------------------------- 阶段 4：校验
    def _verify(self) -> str:
        """在干净子进程里，按"运行时真实加载方式"试一次 CUDA。

        必须复刻 run.py 的注入顺序（sys.path 前置 + nvidia\\*\\bin 的 DLL 目录），
        否则校验的是一个用不到的环境，结果没有意义。
        """
        self.stage.emit("verify", "正在校验 CUDA 是否可用…")
        self._emit("verify", "正在校验 CUDA 是否可用…", pct=99)
        # 只问 is_available() 不够：驱动能认卡就返回 True，但架构不在这套 CUDA 的
        # 编译列表里时，真正跑算子会报 "no kernel image is available"。
        # 所以再算一个 256×256 的矩阵乘法，能算出数才算真的可用。
        code = _boot_prefix() + "\n".join([
            "",
            "import torch",
            "ok = torch.cuda.is_available()",
            "real = False",
            "err = ''",
            "if ok:",
            "    try:",
            "        a = torch.randn(256, 256, device='cuda')",
            "        b = torch.randn(256, 256, device='cuda')",
            "        c = float((a @ b).sum().item())",
            "        torch.cuda.synchronize()",
            "        real = (c == c)",
            "    except Exception as e:",
            "        err = (type(e).__name__ + ': ' + str(e))[:120].replace(chr(10), ' ')",
            "name = torch.cuda.get_device_name(0) if ok else '-'",
            "print('RESULT', ok, real, name.replace(' ', '\u00a0'), err)",
        ])
        try:
            p = subprocess.run([str(PY), "-c", code], cwd=str(ROOT), capture_output=True,
                               text=True, timeout=240, creationflags=_no_window())
            log("校验输出：\n" + (p.stdout or "") + "\n" + (p.stderr or ""))
            for line in reversed((p.stdout or "").splitlines()):
                line = line.strip()
                if not line.startswith("RESULT "):
                    continue
                parts = line.split(" ", 4)
                ok = parts[1].lower() == "true"
                real = parts[2].lower() == "true" if len(parts) > 2 else False
                name = parts[3].replace("\u00a0", " ") if len(parts) > 3 else ""
                if ok and not real:
                    log(f"显卡可用但算子跑不动：{parts[4] if len(parts) > 4 else ''}")
                    return ""
                return name if (ok and real) else ""
            return ""
        except Exception as e:
            log(f"校验异常：{e}")
            return ""

    # ---------------------------------------------------------- 主流程
    def run(self):
        import requests

        t0 = time.time()
        log("=" * 60)
        log(f"开始安装 GPU 组件：{self.spec} @ {self.index} → {TARGET_DIR}")
        session = None
        try:
            gpu = nvidia_name()
            if not gpu:
                self.done.emit(False, "未检测到 NVIDIA 显卡，继续使用 CPU 即可。")
                return
            if not PY.exists():
                self.done.emit(False, "找不到内置 Python，无法安装。")
                return
            try:
                free = shutil.disk_usage(str(ROOT)).free
                if free and free < MIN_FREE:
                    self.done.emit(False, "磁盘剩余空间不足 10 GB，先清理空间再安装。")
                    return
            except Exception:
                pass

            session = requests.Session()
            session.headers.update({"User-Agent": "ShiYinChengZi/2.0"})
            # 系统代理指向本机但没开时，requests 也会被拖死，按实情决定是否信任
            session.trust_env = use_env_proxy()
            urls = self._plan()
            self._head_sizes(session, urls)
            self.stage.emit("download",
                            f"准备下载 {len(urls)} 个组件，共 {fmt_bytes(self._total)}")
            self._download_all(session, urls)
            self._install(len(urls))
            name = self._verify()
            write_profile(self.profile, name)
            if name:
                self.stage.emit("done", f"已启用 · {name}")
                self.done.emit(True, f"GPU 组件已安装（{name}）。重启软件后 Whisper 会自动走 GPU。")
            else:
                self.stage.emit("done", "torch 已装，但 CUDA 暂不可用")
                self.done.emit(True, "torch 已安装，但 CUDA 暂不可用（已安装 · 未启用）；"
                                     "重启后会自动用 CPU，可检查显卡驱动版本，或换另一套组件再试。")
        except _Cancelled:
            log("用户取消安装")
            self.stage.emit("cancel", "已取消")
            self.done.emit(False, "已取消下载")
        except Exception as e:
            log("安装失败：\n" + repr(e))
            self.stage.emit("error", "安装失败")
            self.done.emit(False, f"{e}")
        finally:
            if session is not None:
                session.close()
            log(f"本次安装耗时 {time.time() - t0:.0f} 秒")


def _is_locked(path: Path) -> bool:
    """用改名探一下目录是否被占用（改名不会被"删一半"，比直接 rmtree 安全）。"""
    probe = path.with_name(path.name + ".__probe")
    try:
        os.rename(str(path), str(probe))
    except OSError:
        return True
    try:
        os.rename(str(probe), str(path))
    except OSError:
        pass
    return False


_LEGACY_SIZE_CACHE = {"t": 0.0, "v": 0}


def legacy_size() -> int:
    """site-packages 里旧副本占多少字节（结果缓存 5 分钟）。"""
    now = time.time()
    if now - _LEGACY_SIZE_CACHE["t"] < 300:
        return _LEGACY_SIZE_CACHE["v"]
    total = 0
    for p in legacy_paths():
        for dirpath, _dirnames, files in os.walk(str(p)):
            for fn in files:
                try:
                    total += os.path.getsize(os.path.join(dirpath, fn))
                except OSError:
                    pass
    _LEGACY_SIZE_CACHE.update({"t": now, "v": total})
    return total


def adopt_legacy() -> str:
    """老版本把 torch 装在 site-packages 里，这里做一次性收编。

    只在"新目录还没有组件"时搬过来（同盘改名，瞬间完成，不用重下 3.4 GB）。
    两边都有 = 升级后重复了，**不自动删**：那是几个 GB 的数据，
    交给用户在设置页点「清理旧版残留」确认后再删。
    """
    sp = Path(PY).parent / "Lib" / "site-packages"
    old = sp / "torch"
    if not old.is_dir():
        return ""
    if (TARGET_DIR / "torch").is_dir():
        return "dup"
    if _is_locked(old):
        log("旧的 GPU 组件目录正被占用，本次跳过整理")
        return ""
    try:
        TARGET_DIR.mkdir(parents=True, exist_ok=True)
        moved = []
        for p in legacy_paths():
            dst = TARGET_DIR / p.name
            if dst.exists():
                continue
            shutil.move(str(p), str(dst))
            moved.append(p.name)
        if moved:
            log("已把 GPU 组件迁移到 runtime\\gpu：" + "、".join(moved))
            if not PROFILE_JSON.is_file():
                write_profile("cu128", nvidia_name())
            _LEGACY_SIZE_CACHE.update({"t": 0.0, "v": 0})
            return "moved"
    except Exception as e:
        log(f"整理旧版 GPU 组件失败（不影响使用）：{e}")
    return ""


def dedupe_legacy() -> tuple:
    """删掉 site-packages 里的旧副本。前提是 runtime\\gpu 里已经有一套可用的。"""
    if not (TARGET_DIR / "torch").is_dir():
        return False, "新目录里还没有组件，不能删旧的。"
    paths = [p for p in legacy_paths() if p.exists()]
    if not paths:
        return True, "没有发现旧版残留。"
    if torch_loaded_here():
        return False, "当前窗口已经加载了组件，重启软件后再清理。"
    root = Path(PY).parent / "Lib" / "site-packages" / "torch"
    if root.exists() and _is_locked(root):
        return False, "组件正被另一个窗口占用，关掉它再试。"
    failed = []
    for p in paths:
        try:
            _force_rmtree(p)
        except Exception as e:
            log(f"清理 {p} 失败：{e}")
            failed.append(p)
    if failed:
        _mark_pending(failed)
        return False, "部分文件被占用，已记录，下次启动会自动清理。"
    _LEGACY_SIZE_CACHE.update({"t": 0.0, "v": 0})
    log("已清理 site-packages 里的旧版 GPU 组件")
    return True, "旧版残留已清理干净。"


# ====================================================================== 运行时挂载
DLL_HANDLES = []


def bootstrap() -> bool:
    """把 runtime\\gpu 挂到 sys.path 最前面，并注册 DLL 目录。

    **必须在任何 import torch 之前调用**（app\\run.py 的最开头）。
    这一步决定了 GPU 组件装没装、装的是哪一套，也决定了能否"删目录即卸载"。
    """
    if not (TARGET_DIR / "torch" / "__init__.py").exists():
        return False
    p = str(TARGET_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)
    # torch 官方包会自己找兄弟目录的 nvidia 包，但镜像包不一定，显式注册更保险。
    for d in sorted(glob.glob(str(TARGET_DIR / "nvidia" / "*" / "bin"))):
        if not os.path.isdir(d):
            continue
        try:
            DLL_HANDLES.append(os.add_dll_directory(d))
        except OSError:
            pass
    lib = TARGET_DIR / "torch" / "lib"
    if lib.is_dir():
        try:
            DLL_HANDLES.append(os.add_dll_directory(str(lib)))
        except OSError:
            pass
    log(f"GPU 组件已挂载：{TARGET_DIR}")
    return True


def release_dll_handles() -> None:
    """卸载前必须先放掉 DLL 目录句柄，否则 Windows 不让删目录。"""
    while DLL_HANDLES:
        h = DLL_HANDLES.pop()
        try:
            h.close()
        except Exception:
            pass


def _force_rmtree(path: Path) -> None:
    """删目录，带三道保险：不许删盘根、系统目录、软件根目录。"""
    import stat

    p = Path(path).resolve()
    root = ROOT.resolve()
    if len(p.parts) <= 2:
        raise ValueError(f"拒绝删除过浅的路径：{p}")
    if p == root or p == root.parent or root.is_relative_to(p):
        raise ValueError(f"拒绝删除软件目录或其上级：{p}")
    for bad in (r"C:\Windows", r"C:\Program Files", r"C:\Program Files (x86)",
                r"C:\ProgramData", r"C:\Users"):
        if p == Path(bad).resolve():
            raise ValueError(f"拒绝删除系统目录：{p}")

    def _retry(func, target, _exc):
        try:
            os.chmod(target, stat.S_IWRITE)
            func(target)
        except Exception:
            pass

    try:
        shutil.rmtree(str(p), onexc=_retry)      # Python 3.12+
    except TypeError:
        shutil.rmtree(str(p), onerror=_retry)    # Python 3.11 及更早


def legacy_paths() -> list:
    """老版本把 torch 装在 site-packages 里，这里列出来，卸载时一起清掉。"""
    sp = Path(PY).parent / "Lib" / "site-packages"
    out = []
    if not sp.is_dir():
        return out
    for n in ("torch", "torchaudio", "torchgen", "functorch"):
        p = sp / n
        if p.exists():
            out.append(p)
    for pat in ("nvidia", "nvidia_*_cu*", "torch-*.dist-info", "torchaudio-*.dist-info",
                "functorch-*.dist-info", "torchgen-*.dist-info"):
        for p in sp.glob(pat):
            if p.is_dir() and p not in out:
                out.append(p)
    return out


def _allowed_delete_paths() -> set:
    """允许删除的路径白名单。

    只有这些地方的东西才可能被卸载流程删掉——即使 pending 文件被改坏，
    也不会碰到 site-packages 里的其它包（transformers / numpy / sympy 等）。
    """
    allow = {TARGET_DIR.resolve(), CACHE_DIR.resolve()}
    sp = Path(PY).parent / "Lib" / "site-packages"
    for n in ("torch", "torchaudio", "torchgen", "functorch"):
        allow.add((sp / n).resolve())
    for pat in ("nvidia", "nvidia_*_cu*", "torch-*.dist-info", "torchaudio-*.dist-info",
                "functorch-*.dist-info", "torchgen-*.dist-info"):
        for p in sp.glob(pat):
            allow.add(p.resolve())
    return allow


def _mark_pending(paths) -> None:
    try:
        PENDING_FILE.parent.mkdir(parents=True, exist_ok=True)
        text = "\n".join(str(p) for p in paths)
        PENDING_FILE.write_text(text, encoding="utf-8")
    except Exception:
        pass


def clean_pending() -> bool:
    """上次卸载没删干净（文件被占用），这次启动时补删。返回是否做过清理。"""
    if not PENDING_FILE.is_file():
        return False
    try:
        txt = PENDING_FILE.read_text(encoding="utf-8", errors="replace")
    except Exception:
        txt = ""
    targets = [Path(x.strip()) for x in txt.splitlines() if x.strip()]
    if not targets:
        targets = [TARGET_DIR]
    allowed = _allowed_delete_paths()
    failed = []
    skipped = []
    for t in targets:
        if not t.exists():
            continue
        if t.resolve() not in allowed:
            skipped.append(str(t))
            log(f"跳过白名单之外的路径，不删除：{t}")
            continue
        try:
            _force_rmtree(t)
        except Exception as e:
            log(f"补删 {t} 失败：{e}")
            failed.append(t)
    if failed:
        _mark_pending(failed)
        return False
    try:
        PENDING_FILE.unlink()
    except OSError:
        pass
    log(f"已完成上次遗留的卸载：{len(targets)} 个目录")
    return True


def uninstall_gpu() -> tuple:
    """删掉 runtime\\gpu（以及老版本留在 site-packages 的副本）。返回 (ok, 文案)。

    本进程若无 torch（正常情况：torch 只在子进程里 import），删完即彻底干净。
    若还有别的窗口正在用（它已加载 torch 的 dll），删除会失败 → 记 pending 下次启动补删。
    """
    global _STATE_CACHE
    targets = []
    if TARGET_DIR.exists():
        targets.append(TARGET_DIR)
    for p in legacy_paths():
        if p not in targets and p.exists():
            targets.append(p)

    if not targets:
        _STATE_CACHE = {"t": 0.0, "data": None}
        try:
            PENDING_FILE.unlink()
        except OSError:
            pass
        return True, "GPU 组件已不在，无需卸载。"

    if torch_loaded_here():
        _mark_pending(targets)
        return False, ("当前窗口已经加载了 GPU 组件，文件被占用。\n"
                       "已记录，关闭软件后下次启动会自动清理干净。")

    release_dll_handles()
    p = str(TARGET_DIR)
    sys.path[:] = [x for x in sys.path if str(x) != p]

    failed = []
    for t in targets:
        try:
            _force_rmtree(t)
        except Exception as e:
            log(f"卸载 {t} 失败：{e}")
            failed.append(t)
    if failed:
        _mark_pending(failed)
        return False, ("有文件正在被占用（可能是另一个正在运行的窗口）。\n"
                       "已记录，下次启动软件时会自动清理干净。")

    # 下载缓存跟着清，省几个 G 的磁盘
    try:
        if CACHE_DIR.is_dir():
            _force_rmtree(CACHE_DIR)
    except Exception:
        pass
    try:
        PENDING_FILE.unlink()
    except OSError:
        pass

    _STATE_CACHE = {"t": 0.0, "data": None}
    log(f"GPU 组件已卸载：清理了 {len(targets)} 个目录")
    return True, "GPU 组件已卸载，已恢复 CPU 模式（Whisper 仍可正常转写）。"