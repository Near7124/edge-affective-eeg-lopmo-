#!/usr/bin/env python
"""
Isolated-Subprocess Torch-Free Real-Device Profiler (`profile_embedded_devices_v3_1.py`).
Updates in v3.1 over v3.0:
  1) Saved as `profile_embedded_devices_v3_1.py` so v3.0 (51.75 Hz) and v3.1 (54.0 Hz) logs never mix.
  2) Enforces `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`,
     and `NUMEXPR_NUM_THREADS` inside `run_child_task` BEFORE importing NumPy/SciPy/PyTorch, even
     when `--child-task` is invoked directly in a shell loop.
  3) Uses exact validated `54.0 Hz` Kaiser FIR anti-alias cutoff for 128 Hz (`85.0 Hz` for 200 Hz)
     and 64-bit safe Windows `ctypes` `GetProcessMemoryInfo` (`restype` & `argtypes`).
  4) Detects real CPU model name and physical RAM (GB) across Windows, Linux, and Android Termux.
"""
import argparse
import csv
import json
import math
import os
import platform
import re
import subprocess
import sys
import threading
import time
from pathlib import Path


def get_hardware_specs() -> dict:
    """Detects exact CPU model name and total physical RAM (GB) across Windows, Linux, and Android."""
    cpu_model = platform.processor() or platform.machine()
    ram_gb = float("nan")
    if sys.platform == "win32":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            if val and str(val).strip():
                cpu_model = str(val).strip()
        except Exception:
            pass
        try:
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            ms = MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                ram_gb = round(float(ms.ullTotalPhys) / (1024.0 ** 3), 2)
        except Exception:
            pass
    else:
        try:
            p_cpu = Path("/proc/cpuinfo")
            if p_cpu.exists():
                for ln in p_cpu.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if any(ln.lower().startswith(k) for k in ("model name", "hardware", "processor")):
                        parts = ln.split(":", 1)
                        if len(parts) == 2 and parts[1].strip() and not parts[1].strip().isdigit():
                            cpu_model = parts[1].strip()
                            break
        except Exception:
            pass
        try:
            p_mem = Path("/proc/meminfo")
            if p_mem.exists():
                for ln in p_mem.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if ln.startswith("MemTotal:"):
                        kb = float(ln.split()[1])
                        ram_gb = round(kb / (1024.0 ** 2), 2)
                        break
        except Exception:
            pass
    return {"cpu_model": cpu_model, "ram_gb": ram_gb, "logical_cores": os.cpu_count() or 1}


def _get_os_peak_rss_mb() -> float:
    """Zero-dependency OS Peak RSS (MB) across Linux/Jetson/RPi/Termux, macOS, and 64-bit Windows."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            k32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            k32.GetCurrentProcess.argtypes = []
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            hproc = k32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
                return float(pmc.PeakWorkingSetSize) / 1e6
        except Exception:
            pass
    else:
        try:
            import resource
            val = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            return (val / 1e6) if sys.platform == "darwin" else (val / 1e3)
        except Exception:
            pass
    try:
        import psutil
        return float(psutil.Process(os.getpid()).memory_info().rss) / 1e6
    except Exception:
        return float("nan")


def _get_current_rss_mb() -> float:
    try:
        import psutil
        return float(psutil.Process(os.getpid()).memory_info().rss) / 1e6
    except Exception:
        return _get_os_peak_rss_mb()


def run_child_task(args):
    """Executes ONE isolated benchmark inside a fresh Python process with strict thread pinning."""
    thr_use = max(1, int(args.threads))
    # Enforce BLAS/OpenMP thread pinning BEFORE importing NumPy, SciPy, or PyTorch!
    for env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_k] = str(thr_use)

    import gc
    import numpy as np

    task = args.child_task
    n_ch = args.channels
    dur_sec = args.duration_sec
    min_iters = args.min_iters
    idle_mw = args.idle_mw
    jetson_power = args.jetson_power
    use_cuda = (args.device == "cuda")

    class _JetsonPow:
        def __init__(self, en):
            self.en = en; self.samples = []; self._p = None; self._t = None
        def start(self):
            if not self.en: return
            try:
                self._p = subprocess.Popen(["tegrastats", "--interval", "100"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                def _rd():
                    for ln in self._p.stdout:
                        m = re.search(r"VDD_IN\s+(\d+)mW", ln) or re.search(r"POM_5V_IN\s+(\d+)/", ln)
                        if m: self.samples.append(float(m.group(1)))
                self._t = threading.Thread(target=_rd, daemon=True); self._t.start()
            except FileNotFoundError:
                self.en = False
        def stop(self):
            if not self.en or self._p is None: return float("nan")
            self._p.terminate(); self._p.wait(timeout=3)
            return float(np.mean(self.samples)) if self.samples else float("nan")

    def _bench(fn, sync_cuda=False):
        for _ in range(5): fn()
        if sync_cuda:
            import torch
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        gc.collect()
        rss_before = _get_current_rss_mb()
        pm = _JetsonPow(jetson_power); pm.start()
        t0 = time.perf_counter(); n_it = 0
        while (n_it < min_iters) or ((time.perf_counter() - t0) < dur_sec):
            fn(); n_it += 1
        if sync_cuda:
            import torch
            torch.cuda.synchronize()
        el = time.perf_counter() - t0
        avg_mw = pm.stop()
        peak_rss = _get_os_peak_rss_mb()
        delta_rss = max(0.0, peak_rss - rss_before) if (math.isfinite(peak_rss) and math.isfinite(rss_before)) else float("nan")
        vram_mb = float("nan")
        if sync_cuda:
            import torch
            vram_mb = round(torch.cuda.max_memory_allocated() / 1e6, 2)
        ms = (el * 1000.0) / n_it
        net_mw = (avg_mw - idle_mw) if (math.isfinite(avg_mw) and math.isfinite(idle_mw)) else float("nan")
        en_mj = (max(0.0, net_mw) * el / n_it) if math.isfinite(net_mw) else float("nan")
        return {
            "Profiler_Ver": "v3.1", "Threads": thr_use, "n_iters": n_it,
            "Lat_ms_10s": round(ms, 3), "Lat_ms_60s": round(ms * 6.0, 2),
            "Standalone_Peak_RSS_MB": round(peak_rss, 2) if math.isfinite(peak_rss) else None,
            "Loop_RSS_Delta_MB": round(delta_rss, 2) if math.isfinite(delta_rss) else None,
            "VRAM_Peak_MB": vram_mb if math.isfinite(vram_mb) else None,
            "Active_mW": round(avg_mw, 1) if math.isfinite(avg_mw) else None,
            "Net_mW": round(net_mw, 1) if math.isfinite(net_mw) else None,
            "Net_Energy_mJ_10s": round(en_mj, 3) if math.isfinite(en_mj) else None,
        }

    rng = np.random.default_rng(42)

    # --- A. TORCH-FREE NUMPY + SCIPY TASKS ---
    if task in ("frontend_128", "frontend_200", "edge_model_only", "edge_end_to_end"):
        from scipy import signal
        assert "torch" not in sys.modules, "ERROR: torch was imported in a torch-free task!"

        BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
        WIN_S, STRIDE_S = 512, 256
        _WIN = np.hanning(WIN_S)[None, None, :]
        _DENOM = float(np.sum(_WIN ** 2) * 128)
        _FREQS = np.fft.rfftfreq(WIN_S, d=1.0 / 128)
        _DF = float(_FREQS[1] - _FREQS[0])
        _BMASKS = [(_FREQS >= lo) & ((_FREQS <= hi) if i == 4 else (_FREQS < hi)) for i, (lo, hi) in enumerate(BANDS)]

        def _make_fs(tfs, lo, hi):
            bn, an = signal.iirnotch(50.0, Q=30.0, fs=250.0)
            sn = signal.tf2sos(bn, an)
            sb = signal.butter(4, [lo, min(hi, 112.5)], btype="bandpass", fs=250.0, output="sos")
            g = math.gcd(250, tfs); up, dn = tfs // g, 250 // g
            hl = max(32 * max(up, dn) // 4, int(round(0.0625 * 250 * up)))
            cutoff_hz = min(54.0, 0.45 * min(250.0, float(tfs))) if tfs == 128 else min(85.0, 0.45 * min(250.0, float(tfs)))
            hf = up * signal.firwin(2 * hl + 1, cutoff=cutoff_hz / (0.5 * 250 * up), window=("kaiser", 5.0))
            al = 1.0 - math.exp(-1.0 / (2.0 * tfs))
            return sn, sb, up, dn, hf, tfs, np.array([al]), np.array([1.0, -(1.0 - al)])

        def _run_fe(raw, fst, dg):
            sn, sb, up, dn, hf, tfs, be, ae = fst
            C = raw.shape[0]; max_i = 2 if C <= 16 else 4; cap = 250.0 if C <= 16 else 350.0
            x, _ = signal.sosfilt(sn, raw, axis=-1, zi=signal.sosfilt_zi(sn)[:, None, :] * raw[:, 0][None, :, None])
            x, _ = signal.sosfilt(sb, x, axis=-1, zi=signal.sosfilt_zi(sb)[:, None, :] * x[:, 0][None, :, None])
            x -= np.median(x, axis=0, keepdims=True)
            x = signal.upfirdn(hf, x, up=up, down=dn, axis=-1)[..., :10 * tfs]
            x2 = x * x
            ve, _ = signal.lfilter(be, ae, x2, axis=1, zi=signal.lfilter_zi(be, ae)[None, :] * x2[:, 0:1])
            rms = np.sqrt(np.maximum(ve, 1e-12))
            lr = np.log(rms + 1e-8); m = np.median(lr, axis=0, keepdims=True)
            mad = np.median(np.abs(lr - m), axis=0, keepdims=True) * 1.4826 + 1e-6
            bad = (np.abs(lr - m) / mad > 5.0) | (rms > 250.0) | (rms < 0.2)
            nb = bad.sum(axis=0); need = (nb >= 1) & (nb <= max_i)
            if np.any(need):
                ni = np.where(need)[0]
                pw = (1 << np.arange(C, dtype=np.uint64))[:, None]
                cd = (bad[:, ni].astype(np.uint64) * pw).sum(axis=0)
                for c_val in np.unique(cd):
                    ts = ni[cd == c_val]
                    bc = [c for c in range(C) if (int(c_val) >> c) & 1]
                    gc_ = [c for c in range(C) if not ((int(c_val) >> c) & 1)]
                    for b in bc:
                        w = 1.0 / (dg[b, gc_] ** 2 + 1e-4); w /= w.sum()
                        x[b, ts] = w @ x[gc_][:, ts]
            x = cap * np.tanh(x / cap)
            x -= x.mean(axis=0, keepdims=True)
            return x

        def _run_edge(x128, lw, smu, svar):
            C = x128.shape[0]; nw = (x128.shape[1] - WIN_S) // STRIDE_S + 1
            s0, s1 = x128.strides
            seg = np.lib.stride_tricks.as_strided(x128, shape=(nw, C, WIN_S), strides=(STRIDE_S * s1, s0, s1))
            psd = (np.abs(np.fft.rfft(seg * _WIN, axis=-1)) ** 2) / _DENOM
            psd[..., 1:-1] *= 2.0
            bp = np.empty((nw, C, 5), dtype=np.float64)
            for bi, bm in enumerate(_BMASKS): bp[..., bi] = np.maximum(psd[..., bm].sum(-1) * _DF, 1e-8)
            ade = 0.5 * np.log(2.0 * np.pi * np.e * bp)
            rde = ade - ade.mean(-1, keepdims=True)
            lrp = np.log(bp / np.maximum(bp.sum(-1, keepdims=True), 1e-8))
            v0 = seg.var(-1) + 1e-8; d1 = np.diff(seg, axis=-1); v1 = d1.var(-1) + 1e-8
            v2 = np.diff(d1, axis=-1).var(-1) + 1e-8; mob = np.sqrt(v1 / v0)
            comp = np.clip(np.sqrt(v2 / v1) / (mob + 1e-8), 0.0, 10.0)
            tk = np.concatenate([ade, rde, lrp, np.stack([np.log(v0), mob, comp], -1)], -1).astype(np.float32)
            tk[:, :, 0:5] -= np.median(tk[:, :, 1:5], axis=(1, 2), keepdims=True)
            tk[:, :, 15:16] -= np.median(tk[:, :, 15:16], axis=1, keepdims=True)
            tk = np.clip(tk, -12.0, 12.0)
            mu = (4.0 * smu + tk.mean(0)) / 5.0
            sd = np.sqrt(np.maximum((4.0 * (svar + smu ** 2) + (tk ** 2).mean(0)) / 5.0 - mu * mu, 0.05 * svar))
            feat = np.clip((tk - mu[None]) / sd[None], -6.0, 6.0).mean(0).ravel()
            return float(1.0 / (1.0 + math.exp(-float(feat @ lw))))

        raw = rng.standard_normal((n_ch, 2500)) * 15.0
        raw[0, :] += rng.standard_normal(2500) * 3000.0
        dg = np.ones((n_ch, n_ch)) - np.eye(n_ch)
        fs128 = _make_fs(128, 1.0, 45.0)
        fs200 = _make_fs(200, 0.3, 75.0)
        lw = rng.standard_normal(n_ch * 18).astype(np.float32) * 0.01
        smu, svar = np.zeros((1, 18), np.float32), np.ones((1, 18), np.float32)
        n_pe = n_ch * 18 + 1; kb_e = round((n_pe * 4 + 36 * 4) / 1024.0, 2)

        if task == "frontend_128":
            res = _bench(lambda: _run_fe(raw, fs128, dg))
            out = {"Runtime": "NumPy_SciPy_TorchFree", "Component": "FrontEnd_CausalGuard_128Hz", "Model": "Shared_128Hz_FrontEnd", "Deployed_Params": 0, "Raw_Net_Params": 0, "Model_KB": 0.0, **res}
        elif task == "frontend_200":
            res = _bench(lambda: _run_fe(raw, fs200, dg))
            out = {"Runtime": "NumPy_SciPy_TorchFree", "Component": "FrontEnd_CausalGuard_200Hz", "Model": "Shared_200Hz_FrontEnd", "Deployed_Params": 0, "Raw_Net_Params": 0, "Model_KB": 0.0, **res}
        elif task == "edge_model_only":
            x128 = _run_fe(raw, fs128, dg)
            res = _bench(lambda: _run_edge(x128, lw, smu, svar))
            out = {"Runtime": "NumPy_SciPy_TorchFree", "Component": "ModelOnly_Tokens_EBCSN_LR", "Model": "FrozenEdge_Calibrated", "Deployed_Params": n_pe, "Raw_Net_Params": n_pe, "Model_KB": kb_e, **res}
        else:
            res = _bench(lambda: _run_edge(_run_fe(raw, fs128, dg), lw, smu, svar))
            out = {"Runtime": "NumPy_SciPy_TorchFree", "Component": "Total_EndToEnd_128Hz", "Model": "FrozenEdge_Calibrated", "Deployed_Params": n_pe, "Raw_Net_Params": n_pe, "Model_KB": kb_e, **res}
        print("JSON_RESULT:" + json.dumps(out))
        return

    # --- B. TORCH-FREE ONNX RUNTIME TASK ---
    if task.startswith("onnx:"):
        import onnxruntime as ort
        assert "torch" not in sys.modules, "ERROR: torch was imported in an ONNX-only task!"
        ox_p = Path(task.split("onnx:", 1)[1])
        so = ort.SessionOptions()
        so.intra_op_num_threads = thr_use
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(ox_p), sess_options=so, providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        shp = [1 if (d is None or isinstance(d, str)) else int(d) for d in inp.shape]
        x_np = rng.standard_normal(shp).astype(np.float32) * 0.15
        res = _bench(lambda: sess.run(None, {inp.name: x_np}))
        out = {"Runtime": "ONNXRuntime_TorchFree", "Component": "ModelOnly_ONNX_CPU", "Model": ox_p.stem, "Deployed_Params": -1, "Raw_Net_Params": -1, "Model_KB": round(ox_p.stat().st_size / 1024.0, 2), **res}
        print("JSON_RESULT:" + json.dumps(out))
        return

    # --- C. PYTORCH ISOLATED MODEL TASKS ---
    import torch
    import torch.nn as nn
    torch.set_num_threads(thr_use)
    dev = torch.device("cuda" if (use_cuda and torch.cuda.is_available()) else "cpu")
    sync = (dev.type == "cuda")

    def _eb_step(pen, w, mu0, var0):
        mu = (4.0 * mu0 + pen) / 5.0
        sd = np.sqrt(np.maximum((4.0 * (var0 + mu0 ** 2) + pen * pen) / 5.0 - mu * mu, 0.05 * var0))
        return float(1.0 / (1.0 + math.exp(-float(np.clip((pen - mu) / sd, -6.0, 6.0) @ w))))

    if task in ("eegnet_cal", "eegconformer_cal"):
        if task == "eegnet_cal":
            class _Net(nn.Module):
                def __init__(self, c):
                    super().__init__()
                    self.b1 = nn.Sequential(nn.Conv2d(1, 8, (1, 64), padding=(0, 32), bias=False), nn.BatchNorm2d(8), nn.Conv2d(8, 16, (c, 1), groups=8, bias=False), nn.BatchNorm2d(16), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(0.25))
                    self.b2 = nn.Sequential(nn.Conv2d(16, 16, (1, 16), padding=(0, 8), groups=16, bias=False), nn.Conv2d(16, 16, (1, 1), bias=False), nn.BatchNorm2d(16), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(0.25))
                    self.pp = nn.AdaptiveAvgPool2d((1, 4)); self.cls = nn.Linear(64, 2)
                def pen(self, x): return self.pp(self.b2(self.b1(x.unsqueeze(1)))).flatten(1)
            net, d_pen, shp, mname = _Net(n_ch).to(dev).eval(), 64, (1, n_ch, 1280), "EEGNet82_Calibrated"
        else:
            class _Net(nn.Module):
                def __init__(self, c):
                    super().__init__()
                    self.pe = nn.Sequential(nn.Conv2d(1, 40, (1, 25), bias=False), nn.Conv2d(40, 40, (c, 1), bias=False), nn.BatchNorm2d(40), nn.ELU(), nn.AvgPool2d((1, 75), stride=(1, 15)), nn.Dropout(0.5), nn.Conv2d(40, 40, (1, 1)))
                    el = nn.TransformerEncoderLayer(40, 10, 160, 0.5, activation="gelu", batch_first=True, norm_first=True)
                    self.enc = nn.TransformerEncoder(el, num_layers=6, enable_nested_tensor=False)
                    self.nm = nn.LayerNorm(40); self.cls = nn.Linear(40, 2)
                def pen(self, x): return self.nm(self.enc(self.pe(x.unsqueeze(1)).squeeze(2).transpose(1, 2))).mean(dim=1)
            net, d_pen, shp, mname = _Net(n_ch).to(dev).eval(), 40, (1, n_ch, 1280), "EEGConformer_Calibrated"
    elif task in ("cbramod_meanpool_cal", "cbramod_allpatch_cal"):
        cb_dir = Path(args.cbramod_dir)
        if not (cb_dir / "models" / "cbramod.py").exists():
            print("JSON_RESULT:" + json.dumps({"SKIPPED": f"Missing CBraMod code at {cb_dir}"}))
            return
        sys.path.insert(0, str(cb_dir))
        from models.cbramod import CBraMod
        bb = CBraMod(in_dim=200, out_dim=200, d_model=200, dim_feedforward=800, seq_len=30, n_layer=12, nhead=8)
        bb.proj_out = nn.Identity()
        if task == "cbramod_meanpool_cal":
            class _CB(nn.Module):
                def __init__(self, b):
                    super().__init__(); self.b = b; self.h = nn.Sequential(nn.Linear(200, 200), nn.ELU()); self.cls = nn.Linear(200, 2)
                def pen(self, x): return self.h(self.b(x).mean(dim=(1, 2)))
            net, d_pen, shp, mname = _CB(bb).to(dev).eval(), 200, (1, n_ch, 10, 200), "CBraMod_FT_MeanPool_Cal"
        else:
            class _CBAP(nn.Module):
                def __init__(self, b, c):
                    super().__init__(); self.b = b
                    self.h = nn.Sequential(nn.Flatten(1), nn.Linear(c * 10 * 200, 2000), nn.ELU(), nn.Linear(2000, 200), nn.ELU())
                    self.cls = nn.Linear(200, 2)
                def pen(self, x): return self.h(self.b(x))
            net, d_pen, shp, mname = _CBAP(bb, n_ch).to(dev).eval(), 200, (1, n_ch, 10, 200), "CBraMod_AllPatch_Cal"
    else:
        raise ValueError(task)

    x_t = torch.randn(*shp, device=dev) * 0.15
    w_d = rng.standard_normal(d_pen).astype(np.float32) * 0.01
    mu0, var0 = np.zeros(d_pen, np.float32), np.ones(d_pen, np.float32)
    raw_p = sum(p.numel() for p in net.parameters())
    dep_p = raw_p - sum(p.numel() for p in net.cls.parameters()) + d_pen + 1
    def _step():
        with torch.no_grad():
            p_np = net.pen(x_t)[0].detach().cpu().numpy()
        return _eb_step(p_np, w_d, mu0, var0)
    res = _bench(_step, sync_cuda=sync)
    out = {"Runtime": f"PyTorch_{dev.type.upper()}", "Component": "ModelOnly_Calibrated", "Model": mname, "Deployed_Params": dep_p, "Raw_Net_Params": raw_p, "Model_KB": round(dep_p * 4 / 1024.0, 2), **res}
    print("JSON_RESULT:" + json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=1, help="1 (primary edge mode) or 0 (all cores)")
    ap.add_argument("--channels", type=int, default=0, help="0 = run both 30 and 12; or specify 30 or 12")
    ap.add_argument("--cbramod-dir", type=str, default=r"H:\#EEG\pretrained_models\cbramod_official")
    ap.add_argument("--onnx-dir", type=str, default="")
    ap.add_argument("--jetson-power", action="store_true")
    ap.add_argument("--idle-sec", type=float, default=15.0)
    ap.add_argument("--duration-sec", type=float, default=10.0)
    ap.add_argument("--min-iters", type=int, default=30)
    ap.add_argument("--repeats-run", type=int, default=1, help="Number of independent 10s runs per task (use 3 for paper table)")
    ap.add_argument("--out", type=str, default="device_profile_v3_1_isolated.csv")
    ap.add_argument("--child-task", type=str, default="")
    ap.add_argument("--idle-mw", type=float, default=float("nan"))
    args = ap.parse_args()

    if args.child_task:
        run_child_task(args)
        return

    specs = get_hardware_specs()
    thr_use = specs["logical_cores"] if args.threads <= 0 else args.threads
    dur_sec = max(args.duration_sec, 30.0) if args.jetson_power else args.duration_sec
    mode_lbl = f"{thr_use}thr" if args.device == "cpu" else "cuda"

    hw_name = specs["cpu_model"]
    if args.device == "cuda":
        r_hw = subprocess.run([sys.executable, "-c", "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"], capture_output=True, text=True)
        if r_hw.returncode == 0 and r_hw.stdout.strip():
            hw_name = r_hw.stdout.strip()

    idle_mw = float("nan")
    if args.jetson_power:
        print(f"Measuring Jetson idle board power for {args.idle_sec:.0f}s...")
        samples = []
        try:
            p_tg = subprocess.Popen(["tegrastats", "--interval", "100"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            t_end = time.time() + args.idle_sec
            while time.time() < t_end:
                ln = p_tg.stdout.readline()
                m = re.search(r"VDD_IN\s+(\d+)mW", ln) or re.search(r"POM_5V_IN\s+(\d+)/", ln)
                if m: samples.append(float(m.group(1)))
            p_tg.terminate(); p_tg.wait(timeout=3)
            idle_mw = sum(samples) / len(samples) if samples else float("nan")
            print(f"  Measured idle VDD_IN = {idle_mw:.1f} mW | Window/task = {dur_sec:.0f}s")
        except FileNotFoundError:
            print("  [WARNING] tegrastats not found; running without power measurement.")
            args.jetson_power = False

    ch_list = [args.channels] if args.channels > 0 else [30, 12]
    env_child = dict(os.environ)
    for env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env_child[env_k] = str(thr_use)

    print(f"=== ISOLATED TORCH-FREE PROFILER v3.1 | Hardware={hw_name} | RAM={specs['ram_gb']} GB | Mode={mode_lbl} | Repeats={args.repeats_run}x{dur_sec:.0f}s ===")
    all_rows = []

    for run_id in range(1, args.repeats_run + 1):
        if args.repeats_run > 1:
            print(f"--- Pass {run_id}/{args.repeats_run} ---")
        for n_ch in ch_list:
            tasks = [
                "frontend_128", "frontend_200", "edge_model_only", "edge_end_to_end",
                "eegnet_cal", "eegconformer_cal", "cbramod_meanpool_cal", "cbramod_allpatch_cal",
            ]
            if args.device == "cpu" and args.onnx_dir and Path(args.onnx_dir).exists():
                for ox in sorted(Path(args.onnx_dir).glob(f"*_{n_ch}ch.onnx")):
                    tasks.append(f"onnx:{ox}")

            fe128_row, fe200_row = None, None
            for tk in tasks:
                cmd = [
                    sys.executable, str(Path(__file__).resolve()),
                    "--child-task", tk, "--device", args.device, "--threads", str(thr_use),
                    "--channels", str(n_ch), "--cbramod-dir", args.cbramod_dir,
                    "--duration-sec", str(dur_sec), "--min-iters", str(args.min_iters),
                    "--idle-mw", str(idle_mw),
                ]
                if args.jetson_power:
                    cmd.append("--jetson-power")
                cp = subprocess.run(cmd, env=env_child, capture_output=True, text=True)
                parsed = None
                for ln in cp.stdout.splitlines():
                    if ln.startswith("JSON_RESULT:"):
                        parsed = json.loads(ln[len("JSON_RESULT:"):])
                if parsed is None:
                    print(f"  [ERROR] run={run_id} task={tk} (C={n_ch}): {cp.stderr.strip()[:250]}")
                    continue
                if "SKIPPED" in parsed:
                    print(f"  [WARNING] task={tk} (C={n_ch}): {parsed['SKIPPED']}")
                    continue
                row = {"Run": run_id, "Hardware": hw_name, "RAM_GB": specs["ram_gb"], "Mode": mode_lbl, "Channels": n_ch, **parsed}
                all_rows.append(row)
                rss_s = f"{row['Standalone_Peak_RSS_MB']:6.1f}" if row["Standalone_Peak_RSS_MB"] is not None else "   nan"
                print(f"  [R{run_id}|C={n_ch:2d}] {row['Model']:25s} | {row['Component']:26s} | {row['Lat_ms_10s']:7.3f} ms/10s | PeakRSS={rss_s} MB | {row['Runtime']}")

                if tk == "frontend_128": fe128_row = row
                elif tk == "frontend_200": fe200_row = row
                elif tk in ("eegnet_cal", "eegconformer_cal", "cbramod_meanpool_cal", "cbramod_allpatch_cal"):
                    fe = fe200_row if "cbramod" in tk else fe128_row
                    if fe is not None:
                        m_fs = 200 if "cbramod" in tk else 128
                        tot_lat = round(fe["Lat_ms_10s"] + row["Lat_ms_10s"], 3)
                        tot_en = (round(fe["Net_Energy_mJ_10s"] + row["Net_Energy_mJ_10s"], 3)
                                  if (fe["Net_Energy_mJ_10s"] is not None and row["Net_Energy_mJ_10s"] is not None) else None)
                        all_rows.append({
                            **row, "Component": f"Total_EndToEnd_{m_fs}Hz",
                            "Lat_ms_10s": tot_lat, "Lat_ms_60s": round(tot_lat * 6.0, 2),
                            "Net_Energy_mJ_10s": tot_en,
                        })

    cols = ["Run", "Profiler_Ver", "Hardware", "RAM_GB", "Mode", "Threads", "Channels", "Runtime", "Component", "Model",
            "Deployed_Params", "Raw_Net_Params", "Model_KB", "n_iters", "Lat_ms_10s", "Lat_ms_60s",
            "Standalone_Peak_RSS_MB", "Loop_RSS_Delta_MB", "VRAM_Peak_MB", "Active_mW", "Net_mW", "Net_Energy_mJ_10s"]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            w.writerow(r)
    print(f"\nSaved isolated torch-free device profile v3.1 -> {args.out}")


if __name__ == "__main__":
    main()
