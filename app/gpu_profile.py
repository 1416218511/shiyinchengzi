# -*- coding: utf-8 -*-
"""显卡能力探测与 GPU 组件编排建议。

设计约束：**本模块永不 import torch**。
torch 一旦被 import，runtime 里的 dll 就被锁住，后续覆盖安装/删除都会失败。
所有硬件信息都从 nvidia-smi 与 WMI 在外部读取。

对外只有三个函数：
  detect()      -> 当前机器的显卡事实（厂商/型号/算力/驱动/显存）
  recommend()   -> 该装哪一套组件，以及为什么
  classify()    -> 每个组件在这个机器上是「推荐 / 可选 / 不推荐」
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]

# 组件编排：以后新增一套（cu126、rocm…）只在这里加一条，UI 与下载器自动跟随。
PROFILES = {
    "cu128": {
        "title": "CUDA 12.8",
        "torch": "torch==2.8.0",
        "index": "https://download.pytorch.org/whl/cu128",
        "cc_min": 7.5,
        "cc_max": 99.0,
        "driver_min": 570.0,
        "desc": "支持 RTX 20 系 ~ 50 系（Turing 及以上）",
        "download_gb": 3.4,
        "install_gb": 7.0,
    },
    "cu118": {
        "title": "CUDA 11.8",
        "torch": "torch==2.4.1",
        "index": "https://download.pytorch.org/whl/cu118",
        "cc_min": 5.0,
        "cc_max": 9.0,
        "driver_min": 452.39,
        "desc": "支持 GTX 9/10 系 ~ RTX 40 系（Pascal 及更早）",
        "download_gb": 2.3,
        "install_gb": 5.0,
    },
}

# 老驱动不返回 compute_cap 时按型号名兜底。顺序有意义：先匹配更具体的前缀。
CC_BY_NAME = [
    ("RTX 50", 12.0), ("RTX 40", 8.9), ("RTX 30", 8.6), ("RTX 20", 7.5),
    ("GTX 16", 7.5), ("GTX 10", 6.1), ("GTX 9", 5.2), ("GTX 7", 3.5),
    ("GTX 6", 3.0),
    ("MX 5", 7.5), ("MX 4", 7.5), ("MX 3", 6.1), ("MX 2", 6.1), ("MX 1", 6.1),
    ("QUADRO RTX", 7.5), ("QUADRO P", 6.1), ("QUADRO M", 5.2),
    ("TESLA V100", 7.0), ("TESLA T4", 7.5), ("TESLA P", 6.1),
    ("H100", 9.0), ("A100", 8.0), ("A10", 8.6), ("A40", 8.6), ("L40", 8.9),
]


def _no_window() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _smi_path() -> str:
    cands = [
        shutil.which("nvidia-smi"),
        r"C:\Windows\System32\nvidia-smi.exe",
        str(Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
            / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe"),
    ]
    for c in cands:
        if c and Path(c).exists():
            return str(c)
    return ""


def _smi_query(exe: str, fields: str) -> str:
    try:
        p = subprocess.run([exe, f"--query-gpu={fields}", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=8,
                           creationflags=_no_window())
        if p.returncode == 0 and (p.stdout or "").strip():
            return p.stdout.strip().splitlines()[0]
    except Exception:
        pass
    return ""


def _wmi_video_names() -> list:
    """没装 N 卡驱动时也能拿到显卡名，用来区分 AMD / Intel / 核显。"""
    if os.name != "nt":
        return []
    try:
        p = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command",
             "Get-CimInstance Win32_VideoController | "
             "ForEach-Object { $_.Name + '|' + $_.AdapterRAM }"],
            capture_output=True, text=True, timeout=12, creationflags=_no_window())
        out = []
        for line in (p.stdout or "").splitlines():
            line = line.strip()
            if line and "|" in line:
                name = line.split("|", 1)[0].strip()
                if name:
                    out.append(name)
        return out
    except Exception:
        return []


def _cc_from_name(name: str) -> Optional[float]:
    up = (name or "").upper()
    for key, cc in CC_BY_NAME:
        if key in up:
            return cc
    return None


def _parse_driver(text: str) -> Optional[float]:
    """把驱动版本统一成 NVIDIA 的 "主.次" 写法。

    nvidia-smi 一般直接给 '561.09'，但 Windows 上个别驱动/地区会返回
    '31.0.15.5222' 这种内部四段号——直接取前两段会得到 31.0，
    被误判成"驱动太旧"。真实规则是把后两段拼起来取后 5 位：155222 → 552.22。
    """
    try:
        nums = [x for x in str(text).replace(",", " ").split() if x]
        for n in nums:
            if "." in n:
                parts = [p for p in n.split(".") if p != ""]
                if len(parts) >= 4:
                    joined = f"{parts[2]}{parts[3]}"
                    if joined.isdigit() and len(joined) >= 5:
                        five = joined[-5:]
                        return float(f"{int(five[:3])}.{five[3:]}")
                if len(parts) >= 2:
                    return float(f"{parts[0]}.{parts[1]}")
                return float(parts[0]) if parts else None
            if n.isdigit():
                return float(n)
    except Exception:
        pass
    return None


def _parse_mem_gb(text: str) -> float:
    """'8151 MiB' / '12288 MiB' → 8.0 / 12.0。"""
    try:
        num = "".join(ch for ch in str(text) if ch.isdigit() or ch == ".")
        val = float(num) if num else 0.0
        if "MIB" in str(text).upper():
            return round(val / 1024, 1)
        return round(val, 1)
    except Exception:
        return 0.0


_DETECT_CACHE = {"t": 0.0, "v": None}   # 一次页面刷新里 UI 会连问好几次，别每次起子进程


def detect() -> dict:
    """当前机器的显卡事实（结果缓存 8 秒，返回副本）。"""
    now = time.time()
    if _DETECT_CACHE["v"] is not None and now - _DETECT_CACHE["t"] < 8:
        return dict(_DETECT_CACHE["v"])
    info = _detect_raw()
    _DETECT_CACHE["t"] = time.time()
    _DETECT_CACHE["v"] = dict(info)
    return info


def _detect_raw() -> dict:
    """返回 {
        vendor: nvidia|amd|intel|none,
        name, cc, driver, mem_gb, source
    }"""
    info = {"vendor": "none", "name": "", "cc": None, "driver": None,
            "mem_gb": 0.0, "source": ""}

    exe = _smi_path()
    if exe:
        line = _smi_query(exe, "name,compute_cap,driver_version,memory.total")
        has_cc = True
        if not line:
            line = _smi_query(exe, "name,driver_version,memory.total")
            has_cc = False
        if line:
            parts = [p.strip() for p in line.split(",")]
            info["vendor"] = "nvidia"
            info["name"] = parts[0] if parts else ""
            info["source"] = "nvidia-smi"
            idx = 1
            if has_cc and len(parts) >= 2:
                try:
                    info["cc"] = float(parts[1])
                except Exception:
                    info["cc"] = None
                idx = 2
            if len(parts) > idx:
                info["driver"] = _parse_driver(parts[idx])
            if len(parts) > idx + 1:
                info["mem_gb"] = _parse_mem_gb(parts[idx + 1])
            if info["cc"] is None:
                info["cc"] = _cc_from_name(info["name"])
            return info

    # 没有 nvidia-smi：用 WMI 看看是不是 AMD / Intel / 核显
    for name in _wmi_video_names():
        low = name.lower()
        if "nvidia" in low:
            info.update({"vendor": "nvidia", "name": name, "source": "wmi",
                         "cc": _cc_from_name(name)})
            return info
        if "amd" in low or "radeon" in low:
            info.update({"vendor": "amd", "name": name, "source": "wmi"})
            return info
        if "intel" in low or "arc" in low:
            info.update({"vendor": "intel", "name": name, "source": "wmi"})
            return info
        if not info["name"]:
            info.update({"vendor": "other", "name": name, "source": "wmi"})
    return info


def recommend(info: Optional[dict] = None) -> tuple:
    """返回 (profile_id, 推荐理由, 附加提示标记)。

    profile_id ∈ PROFILES 或 'cpu'
    """
    info = info or detect()
    vendor = info.get("vendor")
    cc = info.get("cc")
    driver = info.get("driver")

    if vendor != "nvidia":
        if vendor == "amd":
            return ("cpu", "AMD 显卡在 Windows 上无法使用 CUDA，将以 CPU 模式运行", "amd")
        if vendor == "intel":
            return ("cpu", "Intel 显卡暂不支持 GPU 加速，将以 CPU 模式运行", "intel")
        return ("cpu", "未检测到 NVIDIA 显卡，将以 CPU 模式运行", "none")

    if cc is None:
        return ("cu118", "无法识别显卡架构，建议使用兼容性更广的 CUDA 11.8 组件", "unknown")

    if cc < 5.0:
        return ("cpu", "显卡架构过旧（Kepler 及更早），不支持 CUDA 加速", "old")

    if cc >= 7.5:
        if driver is not None and driver < float(PROFILES["cu128"]["driver_min"]):
            return ("cu128",
                    f"显卡是 Turing 及以上架构，可以用 CUDA 12.8；"
                    f"但驱动偏旧（{driver:g}，建议升级到 570 以上）。"
                    f"装完若提示 CUDA 不可用，换 CUDA 11.8 即可", "driver")
        return ("cu128", "你的显卡属于 Turing 及以上架构，CUDA 12.8 能发挥完整性能", "new")

    if driver is not None and driver < float(PROFILES["cu118"]["driver_min"]):
        return ("cu118",
                f"显卡是 Pascal/Maxwell 架构，需要用 CUDA 11.8；"
                f"但驱动太旧（{driver:g}，至少要 452.39），建议先把驱动更新一下", "driver")
    return ("cu118", "你的显卡是 Pascal/Maxwell 架构，CUDA 12.8 版不含它的内核，建议用 CUDA 11.8", "legacy")


def classify(info: Optional[dict] = None) -> dict:
    """每个组件在这台机器上的定位：recommended / optional / unsupported。"""
    info = info or detect()
    best, _reason, _flag = recommend(info)
    cc = info.get("cc")
    vendor = info.get("vendor")
    driver = info.get("driver")

    out = {}
    for pid, prof in PROFILES.items():
        if vendor != "nvidia":
            out[pid] = "unsupported"
            continue
        if cc is None:
            # 算力都问不出来，就别替用户保证 cu128 能跑；兼容性最广的 cu118 才是稳妥选择
            out[pid] = "recommended" if pid == best else "unsupported"
            continue
        in_cc = (prof["cc_min"] - 0.01) <= cc <= (prof["cc_max"] + 0.01)
        if not in_cc:
            out[pid] = "unsupported"
        elif pid == best:
            out[pid] = "recommended"
        else:
            out[pid] = "optional"
    return out


def summary_line(info: dict) -> str:
    """给界面用的一行事实描述，例如：'12 GB 显存 · 驱动 561.09 · 算力 8.6 · Ampere 架构'。"""
    bits = []
    if info.get("mem_gb"):
        bits.append(f"{info['mem_gb']:g} GB 显存")
    if info.get("driver"):
        bits.append(f"驱动 {info['driver']:g}")
    if info.get("cc") is not None:
        bits.append(f"算力 {info['cc']:.1f}")
    arch = arch_of(info.get("cc"))
    if arch:
        bits.append(f"{arch} 架构")
    if not bits and info.get("name"):
        bits.append(info["name"])
    return " · ".join(bits)


def arch_of(cc: Optional[float]) -> str:
    if cc is None:
        return ""
    if cc >= 10.0:
        return "Blackwell"
    if cc >= 8.9:
        return "Ada"
    if cc >= 8.0:
        return "Ampere"
    if cc >= 7.0:
        return "Turing"
    if cc >= 6.0:
        return "Pascal"
    if cc >= 5.0:
        return "Maxwell"
    return "Kepler"


if __name__ == "__main__":
    i = detect()
    pid, why, flag = recommend(i)
    print("detect   :", i)
    print("summary  :", summary_line(i))
    print("推荐      :", pid, "|", why)
    print("classify :", classify(i))