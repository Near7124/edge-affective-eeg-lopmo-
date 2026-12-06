#!/usr/bin/env python
"""
Hardware-Independent Compute Auditor (`count_all_macs_flops_v2.py`).
Produces:
  1) Analytical FLOP estimates for the Amendment-2 causal front-ends (128 Hz & 200 Hz,
     dynamically reading exact SciPy SOS section counts and Kaiser FIR tap lengths)
     and FrozenEdge (`trial_ms_n4`: single-scale 4 x 512-sample windows, 2 s hop @ 128 Hz,
     where `ms` denotes mean + second-moment EB-CSN).
  2) Measured neural-network FLOPs & MACs via PyTorch `FlopCounterMode` with BOTH
     `torch.backends.mha.set_fastpath_enabled(False)` (when available) AND `torch.enable_grad()`
     on `requires_grad=True` inputs so Transformer/MHA attention is NEVER silently dropped!
  3) Automated sanity assertions on output shapes, penultimate dimensions, parameter counts,
     and Transformer FLOPs (>0 encoder FLOPs on EEGConformer, >=1.5 GFLOPs on 30-ch CBraMod).

Outputs:
  - H:\#EEG\optionA_phase1_profiling\hardware_independent_macs_flops_v2.csv
  - H:\#EEG\optionA_phase1_profiling\macs_flops_conventions_and_audit.txt
"""
import argparse
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode, sdpa_flop_count

def _sdpa_flop_handler(query_shape, key_shape, value_shape, *args, out_shape=None, **kwargs) -> int:
    return sdpa_flop_count(query_shape, key_shape, value_shape)

SDPA_CUSTOM_MAP = {}
for _op_name in dir(torch.ops.aten):
    if "scaled_dot_product" in _op_name and "backward" not in _op_name:
        _op_pkt = getattr(torch.ops.aten, _op_name)
        SDPA_CUSTOM_MAP[_op_pkt] = _sdpa_flop_handler
        if hasattr(_op_pkt, "default"):
            SDPA_CUSTOM_MAP[_op_pkt.default] = _sdpa_flop_handler

# -------------------------------------------------------------------------
# 0. DISABLE MHA FAST PATH & VERIFY FlopCounterMode CONVENTION (1 MAC = 2 FLOPs)
# -------------------------------------------------------------------------
if hasattr(torch.backends, "mha") and hasattr(torch.backends.mha, "set_fastpath_enabled"):
    torch.backends.mha.set_fastpath_enabled(False)

with FlopCounterMode(display=False, custom_mapping=SDPA_CUSTOM_MAP) as _fc0:
    with torch.enable_grad():
        _ = nn.Linear(10, 5, bias=False)(torch.randn(1, 10, requires_grad=True))
assert int(_fc0.get_total_flops()) == 100, f"Unexpected FlopCounterMode convention: {_fc0.get_total_flops()}"

# Self-test: verify Transformer attention is NOT dropped as 0 FLOPs!
_test_enc = nn.TransformerEncoder(
    nn.TransformerEncoderLayer(d_model=40, nhead=4, dim_feedforward=160, batch_first=True, norm_first=False),
    num_layers=1,
).eval()
with FlopCounterMode(display=False, custom_mapping=SDPA_CUSTOM_MAP) as _fc_mha:
    with torch.enable_grad():
        _ = _test_enc(torch.randn(1, 20, 40, requires_grad=True))
_exp_mha = 24 * 20 * 40 * 40 + 4 * 20 * 20 * 40
assert int(_fc_mha.get_total_flops()) == _exp_mha, (
    f"MHA fastpath leak detected! Measured {_fc_mha.get_total_flops()} vs expected {_exp_mha}"
)
del _test_enc


# -------------------------------------------------------------------------
# 1. EXACT SELF-CONTAINED ARCHITECTURES (Random Weights, Zero Disk Weight Load!)
# -------------------------------------------------------------------------
class EEGNet82(nn.Module):
    def __init__(self, n_ch: int, F1: int = 8, D: int = 2, kernel_length: int = 64, dropout: float = 0.25):
        super().__init__()
        F2 = F1 * D
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, kernel_length), padding=(0, kernel_length // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F2, kernel_size=(n_ch, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F2, F2, kernel_size=(1, 16), padding=(0, 8), groups=F2, bias=False),
            nn.Conv2d(F2, F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout),
        )
        self.pool_penult = nn.AdaptiveAvgPool2d((1, 4))
        self.classifier = nn.Linear(F2 * 4, 2)

    def extract_penultimate(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool_penult(self.block2(self.block1(x.unsqueeze(1)))).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_penultimate(x))


class EEGConformer(nn.Module):
    def __init__(self, n_ch: int, d_model: int = 40, n_layers: int = 6, nhead: int = 10, dropout: float = 0.5):
        super().__init__()
        self.patch_embed = nn.Sequential(
            nn.Conv2d(1, d_model, kernel_size=(1, 25), stride=(1, 1), bias=False),
            nn.Conv2d(d_model, d_model, kernel_size=(n_ch, 1), stride=(1, 1), bias=False),
            nn.BatchNorm2d(d_model),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 75), stride=(1, 15)),
            nn.Dropout(dropout),
            nn.Conv2d(d_model, d_model, kernel_size=(1, 1)),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, 2)

    def extract_penultimate(self, x: torch.Tensor) -> torch.Tensor:
        h = self.patch_embed(x.unsqueeze(1)).squeeze(2).transpose(1, 2)
        return self.norm(self.encoder(h)).mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_penultimate(x))


class CBraModMeanPoolWrap(nn.Module):
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.head_penult = nn.Sequential(
            nn.Dropout(0.1), nn.Linear(200, 200), nn.ELU(), nn.Dropout(0.1),
        )
        self.classifier = nn.Linear(200, 2)

    def extract_penultimate(self, x: torch.Tensor) -> torch.Tensor:
        return self.head_penult(self.backbone(x).mean(dim=(1, 2)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_penultimate(x))


class CBraModAllPatchWrap(nn.Module):
    def __init__(self, backbone: nn.Module, n_ch: int, n_patch: int = 10):
        super().__init__()
        self.backbone = backbone
        self.head_penult = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(n_ch * n_patch * 200, 2000), nn.ELU(), nn.Dropout(0.1),
            nn.Linear(2000, 200), nn.ELU(), nn.Dropout(0.1),
        )
        self.classifier = nn.Linear(200, 2)

    def extract_penultimate(self, x: torch.Tensor) -> torch.Tensor:
        return self.head_penult(self.backbone(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_penultimate(x))


def build_cbramod_random_backbone(cbramod_dir: Path) -> nn.Module:
    """Instantiates exact CBraMod architecture with random weights (no checkpoint file required)."""
    if str(cbramod_dir) not in sys.path:
        sys.path.insert(0, str(cbramod_dir))
    from models.cbramod import CBraMod
    bb = CBraMod(in_dim=200, out_dim=200, d_model=200, dim_feedforward=800, seq_len=30, n_layer=12, nhead=8)
    bb.proj_out = nn.Identity()
    return bb


# -------------------------------------------------------------------------
# 2. ANALYTICAL FLOP ESTIMATES (Dynamically Matched to Real SciPy Filters!)
# -------------------------------------------------------------------------
def analytical_frontend_flops(n_ch: int, fs_in: int = 250, target_fs: int = 128, lo_hz: float = 1.0, hi_hz: float = 45.0) -> dict:
    """
    Analytical FLOP estimate per 10s segment (2,500 input samples/ch) for the deployable Amendment-2
    causal front-end. Dynamically constructs the exact SciPy SOS filters and Kaiser FIR resampler
    from `profile_embedded_devices_v3.py` so section counts and tap counts cannot drift!
    Conventions:
      - Direct Form II Transposed biquad = 9 FLOPs/sample/section (5 mul + 4 add)
      - Spatial median ref = C*log2(C) comparisons + C subtractions per sample
      - Polyphase Kaiser FIR = 2 * (numtaps / up) FLOPs per output sample per channel
      - Causal 2s EMA-RMS guard (x^2, 1-pole IIR, sqrt, log, median/MAD, tanh, CAR) = ~30 FLOPs/sample/ch
        (sqrt, log, tanh counted as 1 FLOP each; data-dependent geodesic bad-channel interpolation excluded = 0 on clean EEG)
    """
    T_in = 10 * fs_in
    T_out = 10 * target_fs

    # Dynamically verify SOS sections from SciPy
    b_n, a_n = signal.iirnotch(50.0, Q=30.0, fs=float(fs_in))
    sos_n = signal.tf2sos(b_n, a_n)
    sos_bp = signal.butter(4, [lo_hz, min(hi_hz, 0.45 * fs_in)], btype="bandpass", fs=float(fs_in), output="sos")
    n_sec_notch = int(sos_n.shape[0])
    n_sec_bp = int(sos_bp.shape[0])

    # Dynamically verify Kaiser FIR resampler tap count (exact profiler v3 formula!)
    g = math.gcd(fs_in, target_fs)
    up, dn = target_fs // g, fs_in // g
    half_len = max(32 * max(up, dn) // 4, int(round(0.0625 * fs_in * up)))
    cutoff_hz = min(54.0, 0.45 * min(float(fs_in), float(target_fs))) if target_fs == 128 else min(85.0, 0.45 * min(float(fs_in), float(target_fs)))
    h_fir = signal.firwin(2 * half_len + 1, cutoff=cutoff_hz / (0.5 * fs_in * up), window=("kaiser", 5.0))
    numtaps = int(len(h_fir))
    eff_taps_per_out = numtaps / float(up)

    f_iir = n_ch * T_in * 9 * (n_sec_notch + n_sec_bp)
    f_med = T_in * int(round(n_ch * (math.log2(n_ch) + 1.0)))
    f_fir = int(round(n_ch * T_out * eff_taps_per_out * 2.0))
    f_guard = n_ch * T_out * 30
    tot = f_iir + f_med + f_fir + f_guard
    return {
        "n_sec_notch": n_sec_notch, "n_sec_bp": n_sec_bp,
        "up": up, "down": dn, "numtaps": numtaps, "cutoff_hz": cutoff_hz,
        "eff_taps_per_out": round(eff_taps_per_out, 3),
        "f_iir": f_iir, "f_med": f_med, "f_fir": f_fir, "f_guard": f_guard,
        "total_flops": tot,
    }


def analytical_edge_flops(n_ch: int, fs: int = 128, win_sec: int = 4, stride_sec: int = 2) -> dict:
    """
    Analytical FLOP estimate per 10s segment @ 128 Hz for FrozenEdge (`trial_ms_n4`).
    Single-scale 4 s windows (`N=512`), 2 s hop (`STRIDE=256`) -> `(1280-512)//256 + 1 = 4` windows.
    (`ms` in `trial_ms_n4` denotes trial-level mean + second-moment EB-CSN, NOT multi-scale windows!)
    Conventions:
      - Real FFT = 2.5 * N * log2(N) FLOPs (split-radix real FFT)
      - log / sqrt / clip counted as 1 FLOP each
      - Linear classifier dot product = 2 * (C * 18) FLOPs (C*18 MACs)
    """
    T = 10 * fs
    N = win_sec * fs
    stride = stride_sec * fs
    n_win = (T - N) // stride + 1
    assert n_win == 4 and N == 512

    f_win = n_win * n_ch * N
    f_fft = int(round(n_win * n_ch * 2.5 * N * math.log2(N)))
    f_psd = n_win * n_ch * ((N // 2 + 1) * 4 + 60)
    f_hjorth = n_win * n_ch * (N * 12)
    f_ebcsn = n_win * n_ch * 18 * 15
    f_lr = 2 * n_ch * 18
    tot = f_win + f_fft + f_psd + f_hjorth + f_ebcsn + f_lr
    return {
        "n_win": n_win, "win_samples": N,
        "f_win": f_win, "f_fft": f_fft, "f_psd": f_psd, "f_hjorth": f_hjorth,
        "f_ebcsn": f_ebcsn, "f_lr": f_lr, "total_flops": tot,
    }


# -------------------------------------------------------------------------
# 3. MEASURED NEURAL FLOPs / MACs (MHA Fast Path OFF + enable_grad ON!)
# -------------------------------------------------------------------------
def measure_neural_model(net: nn.Module, shp: tuple, is_cbramod: bool = False, n_ch: int = 30) -> dict:
    net = net.eval()
    x = torch.randn(*shp, requires_grad=True)

    # Verify real forward pass shapes dynamically (no hardcoded d_pen!)
    with torch.no_grad():
        pen_chk = net.extract_penultimate(x.detach())
        out_chk = net(x.detach())
    assert pen_chk.ndim == 2 and pen_chk.shape[0] == 1, f"Unexpected pen shape: {pen_chk.shape}"
    assert out_chk.shape == (1, 2), f"Unexpected logits shape: {out_chk.shape}"
    d_pen = int(pen_chk.shape[1])

    # Count FLOPs with gradients ENABLED so MHA fast path CANNOT bypass FlopCounterMode!
    with FlopCounterMode(mods=net, display=False, custom_mapping=SDPA_CUSTOM_MAP) as fc:
        with torch.enable_grad():
            _ = net(x)

    flops_nn = int(fc.get_total_flops())
    global_ops = {str(op): int(val) for op, val in fc.get_flop_counts().get("Global", {}).items()}
    # CBraMod PatchEmbedding also computes a 200-pt rFFT per (C * 10) patches, which FlopCounterMode does not track
    flops_fft_extra = int(round(n_ch * 10 * 2.5 * 200 * math.log2(200))) if is_cbramod else 0
    # Stage-2 Calibrated EB-CSN + binary LR head on d_pen features (~15 FLOPs EB-CSN + 2 FLOPs LR per dim)
    flops_cal_head = d_pen * 17

    net_params = sum(p.numel() for p in net.parameters())
    cal_total_params = net_params + d_pen + 1  # matches v3 profiler reporting (network + Stage-2 LR head)
    # Also compute exact deployed Calibrated params if the unused 2-class PyTorch classifier is dropped:
    cal_deployed_params = net_params - sum(p.numel() for p in net.classifier.parameters()) + d_pen + 1

    return {
        "d_pen": d_pen,
        "net_params": net_params,
        "cal_total_params": cal_total_params,
        "cal_deployed_params": cal_deployed_params,
        "nn_flops": flops_nn,
        "nn_macs": flops_nn // 2,
        "fft_extra_flops": flops_fft_extra,
        "cal_head_flops": flops_cal_head,
        "model_total_flops": flops_nn + flops_fft_extra + flops_cal_head,
        "global_ops": global_ops,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cbramod-dir", type=str, default=r"H:\#EEG\pretrained_models\cbramod_official")
    ap.add_argument("--out-dir", type=str, default=r"H:\#EEG\optionA_phase1_profiling")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cb_dir = Path(args.cbramod_dir)
    has_cb = (cb_dir / "models" / "cbramod.py").exists()

    rows = []
    audit_lines = [
        "======================================================================",
        "HARDWARE-INDEPENDENT FLOPs & MACs AUDIT (v2 — MHA FASTPATH DISABLED)",
        f"PyTorch {torch.__version__} | FlopCounterMode verified: 1 MAC = 2 FLOPs | MHA self-test: PASS",
        "======================================================================",
    ]

    for n_ch in (30, 12):
        fe128 = analytical_frontend_flops(n_ch, 250, 128, 1.0, 45.0)
        fe200 = analytical_frontend_flops(n_ch, 250, 200, 0.3, 75.0)
        edge = analytical_edge_flops(n_ch, 128, 4, 2)

        if n_ch == 30:
            audit_lines.extend([
                "\n--- DYNAMICALLY VERIFIED FRONT-END & EDGE PIPELINE PARAMETERS ---",
                f"  128 Hz Front-End (250->128): notch={fe128['n_sec_notch']} biquad, BP={fe128['n_sec_bp']} biquads, FIR={fe128['numtaps']} taps (up={fe128['up']}, down={fe128['down']}, eff={fe128['eff_taps_per_out']} taps/out, cutoff={fe128['cutoff_hz']} Hz)",
                f"  200 Hz Front-End (250->200): notch={fe200['n_sec_notch']} biquad, BP={fe200['n_sec_bp']} biquads, FIR={fe200['numtaps']} taps (up={fe200['up']}, down={fe200['down']}, eff={fe200['eff_taps_per_out']} taps/out, cutoff={fe200['cutoff_hz']} Hz)",
                f"  FrozenEdge (128 Hz, 10s)   : {edge['n_win']} windows x {edge['win_samples']} samples (4 s win, 2 s hop; single-scale; `ms` = mean+second-moment EB-CSN)",
                "  Analytical conventions     : biquad=9 FLOPs/samp/sec; spatial median=C*log2(C)+C; guard=30 FLOPs/samp (sqrt/log/tanh=1 FLOP); rFFT=2.5*N*log2(N); bad-ch interpolation excluded (data-dependent, 0 on clean EEG).",
            ])

        rows.append({
            "Channels": n_ch, "Model": "Shared_128Hz_FrontEnd", "Scope": "FrontEnd_Only", "Method": "Analytical_Estimate",
            "d_pen": np.nan, "Net_Params": 0, "Deployed_Params": 0, "Cal_Total_Params": 0,
            "MFLOPs_10s": fe128["total_flops"] / 1e6, "NN_MMACs_10s": np.nan, "MFLOPs_60s": fe128["total_flops"] * 6 / 1e6,
        })
        rows.append({
            "Channels": n_ch, "Model": "Shared_200Hz_FrontEnd", "Scope": "FrontEnd_Only", "Method": "Analytical_Estimate",
            "d_pen": np.nan, "Net_Params": 0, "Deployed_Params": 0, "Cal_Total_Params": 0,
            "MFLOPs_10s": fe200["total_flops"] / 1e6, "NN_MMACs_10s": np.nan, "MFLOPs_60s": fe200["total_flops"] * 6 / 1e6,
        })
        n_edge_p = n_ch * 18 + 1
        rows.append({
            "Channels": n_ch, "Model": "FrozenEdge_Calibrated", "Scope": "Model_Only", "Method": "Analytical_Estimate",
            "d_pen": n_ch * 18, "Net_Params": n_edge_p, "Deployed_Params": n_edge_p, "Cal_Total_Params": n_edge_p,
            "MFLOPs_10s": edge["total_flops"] / 1e6, "NN_MMACs_10s": np.nan, "MFLOPs_60s": edge["total_flops"] * 6 / 1e6,
        })
        rows.append({
            "Channels": n_ch, "Model": "FrozenEdge_Calibrated", "Scope": "Total_EndToEnd", "Method": "Analytical_Estimate",
            "d_pen": n_ch * 18, "Net_Params": n_edge_p, "Deployed_Params": n_edge_p, "Cal_Total_Params": n_edge_p,
            "MFLOPs_10s": (fe128["total_flops"] + edge["total_flops"]) / 1e6, "NN_MMACs_10s": np.nan,
            "MFLOPs_60s": (fe128["total_flops"] + edge["total_flops"]) * 6 / 1e6,
        })

        specs = [
            ("EEGNet82_Calibrated",     EEGNet82(n_ch),     (1, n_ch, 1280), False, fe128),
            ("EEGConformer_Calibrated", EEGConformer(n_ch), (1, n_ch, 1280), False, fe128),
        ]
        if has_cb:
            specs.extend([
                ("CBraMod_FT_MeanPool_Cal", CBraModMeanPoolWrap(build_cbramod_random_backbone(cb_dir)),       (1, n_ch, 10, 200), True, fe200),
                ("CBraMod_AllPatch_Cal",    CBraModAllPatchWrap(build_cbramod_random_backbone(cb_dir), n_ch), (1, n_ch, 10, 200), True, fe200),
            ])
        else:
            audit_lines.append(f"  [WARNING] CBraMod code not found at {cb_dir}; skipped CBraMod for C={n_ch}.")

        audit_lines.append(f"\n--- NEURAL OP BREAKDOWN (C = {n_ch} ch, per 10s segment) ---")
        for mname, net, shp, is_cb, fe in specs:
            r = measure_neural_model(net, shp, is_cbramod=is_cb, n_ch=n_ch)
            # Automated sanity checks so attention can NEVER be silently dropped!
            if "EEGConformer" in mname:
                assert any("scaled_dot_product" in k or "bmm" in k for k in r["global_ops"]), f"Missing attention ops in {mname}: {r['global_ops']}"
                assert r["nn_flops"] > 200e6 if n_ch == 30 else r["nn_flops"] > 90e6
            if is_cb and n_ch == 30:
                assert r["nn_flops"] >= 1.5e9, f"SANITY FAIL: 30-ch {mname} measured only {r['nn_flops']/1e6:.1f} MFLOPs (<1.5 GFLOPs)!"

            audit_lines.append(
                f"  {mname:25s} | d_pen={r['d_pen']:3d} | NetParams={r['net_params']:11,} | CalParams={r['cal_total_params']:11,} "
                f"(DeployedNoCls={r['cal_deployed_params']:11,}) | NN={r['nn_flops']/1e6:8.3f} MFLOPs ({r['nn_macs']/1e6:8.3f} MMACs) "
                f"| fft_extra={r['fft_extra_flops']/1e6:.3f} | ops={r['global_ops']}"
            )
            rows.append({
                "Channels": n_ch, "Model": mname, "Scope": "Model_Only", "Method": "Measured_FlopCounterMode",
                "d_pen": r["d_pen"], "Net_Params": r["net_params"], "Deployed_Params": r["cal_deployed_params"], "Cal_Total_Params": r["cal_total_params"],
                "MFLOPs_10s": r["model_total_flops"] / 1e6, "NN_MMACs_10s": r["nn_macs"] / 1e6,
                "MFLOPs_60s": r["model_total_flops"] * 6 / 1e6,
            })
            rows.append({
                "Channels": n_ch, "Model": mname, "Scope": "Total_EndToEnd", "Method": "Measured_NN_plus_Analytical_FE",
                "d_pen": r["d_pen"], "Net_Params": r["net_params"], "Deployed_Params": r["cal_deployed_params"], "Cal_Total_Params": r["cal_total_params"],
                "MFLOPs_10s": (fe["total_flops"] + r["model_total_flops"]) / 1e6, "NN_MMACs_10s": r["nn_macs"] / 1e6,
                "MFLOPs_60s": (fe["total_flops"] + r["model_total_flops"]) * 6 / 1e6,
            })

    df_out = pd.DataFrame(rows)
    out_csv = out_dir / "hardware_independent_macs_flops_v2.csv"
    df_out.to_csv(out_csv, index=False)

    audit_lines.append("\n--- COMPLETE HARDWARE-INDEPENDENT COMPUTE TABLE ---")
    audit_lines.append(df_out.round(3).to_string(index=False))
    rep_txt = "\n".join(audit_lines)
    (out_dir / "macs_flops_conventions_and_audit.txt").write_text(rep_txt, encoding="utf-8")
    print(rep_txt)
    print(f"\nSaved -> {out_csv}")


if __name__ == "__main__":
    main()
