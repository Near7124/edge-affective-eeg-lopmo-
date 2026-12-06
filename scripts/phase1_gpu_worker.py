#!/usr/bin/env python
"""
Standalone Windows-Safe 4-Worker CUDA Trainer for Phase 1 (`phase1_gpu_worker.py`, v2 Audited).
Supports: EEGNet-8,2 (128 Hz), EEG-Conformer (128 Hz), and CBraMod Fine-Tuned (200 Hz).
v2 Audit Fixes:
  1) Never deletes `net` on the final failed attempt; flags `all_attempts_failed = True` cleanly.
  2) Lean CPU RAM (~3-4 GB/worker): keeps arrays in float16 on CPU, converts batches to float32 on GPU,
     eliminates redundant `X_tr_all` (reuses `pen_it + pen_iv`) and `X_te_eval` (slices from `X_te_full`).
  3) Zero pyarrow dependency (reads `unlocked_manifest.pkl`).
  4) Exact per-step 1-epoch linear warmup + cosine annealing for CBraMod_FT.
  5) Exact pre-registered spare-seed rule: rerun ONCE with the primary seed's assigned spare from [3141, 2718, 1618].
"""
import argparse
import gc
import json
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

torch.set_num_threads(2)
torch.backends.cudnn.benchmark = True
if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

DATA_ROOT = Path(r"H:\#EEG")
CACHE_128_DIR = DATA_ROOT / "unified_cache_v1"
CACHE_200_DIR = DATA_ROOT / "unified_cache_200hz"
PREREG_DIR = DATA_ROOT / "optionA_phase1_prereg"
RES_DIR = DATA_ROOT / "optionA_phase1_results"
JOBS_DIR = RES_DIR / "jobs"
CBRAMOD_DIR = DATA_ROOT / "pretrained_models" / "cbramod_official"
LOCK_FILE = DATA_ROOT / "LOCKED_TEST_SUBJECTS.json"

TRAIN_PERM_SEEDS = [701, 738, 775]
TEST_PERM_SEEDS = [907, 960, 1013]
PRIMARY_SEEDS = [42, 1024, 2026]
SPARE_SEEDS = [3141, 2718, 1618, 1414, 1732]


# =========================================================================
# 1. MODELS (Exact Pre-Registered Architectures)
# =========================================================================
class EEGNet82(nn.Module):
    """Lawhern et al. (JNE 2018) EEGNet-8,2 -> 64-d penultimate segment token."""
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
    """Song et al. (IEEE TNSRE 2023) EEG-Conformer -> 40-d penultimate segment token."""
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


class CBraModFineTuneNet(nn.Module):
    """Pinned CBraMod (strict=True, proj_out=Identity) + pre-registered 200-d penultimate head."""
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.head_penult = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(200, 200),
            nn.ELU(),
            nn.Dropout(0.1),
        )
        self.classifier = nn.Linear(200, 2)

    def extract_penultimate(self, x: torch.Tensor) -> torch.Tensor:
        z = self.backbone(x).mean(dim=(1, 2))
        return self.head_penult(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_penultimate(x))


_CBRAMOD_CLEAN_STATE = None


def build_cbramod_ft() -> CBraModFineTuneNet:
    global _CBRAMOD_CLEAN_STATE
    if str(CBRAMOD_DIR) not in sys.path:
        sys.path.insert(0, str(CBRAMOD_DIR))
    from models.cbramod import CBraMod

    if _CBRAMOD_CLEAN_STATE is None:
        cb_man = json.loads((CBRAMOD_DIR / "cbramod_manifest.json").read_text(encoding="utf-8"))
        st = torch.load(CBRAMOD_DIR / cb_man["hf_weight_file"], map_location="cpu", weights_only=False)
        if isinstance(st, dict) and "state_dict" in st:
            st = st["state_dict"]
        _CBRAMOD_CLEAN_STATE = {(k[7:] if k.startswith("module.") else k): v for k, v in st.items()}

    bb = CBraMod(in_dim=200, out_dim=200, d_model=200, dim_feedforward=800, seq_len=30, n_layer=12, nhead=8)
    res = bb.load_state_dict(_CBRAMOD_CLEAN_STATE, strict=True)
    assert len(res.missing_keys) == 0 and len(res.unexpected_keys) == 0
    bb.proj_out = nn.Identity()
    return CBraModFineTuneNet(bb)


# =========================================================================
# 2. SEGMENTATION, LEAN FLOAT16 DATASET CACHE & STAGE-2 CALIBRATED EB-CSN
# =========================================================================
def slice_end_aligned_segments(x: np.ndarray, seg_len: int) -> np.ndarray:
    C, T = x.shape
    if T <= seg_len:
        out = np.zeros((1, C, seg_len), dtype=np.float32)
        out[0, :, :T] = x
        return out
    starts = list(range(0, T - seg_len + 1, seg_len))
    if starts[-1] + seg_len < T:
        starts.append(T - seg_len)
    return np.stack([x[:, s:s + seg_len] for s in starts], axis=0).astype(np.float32)


def fit_source_prior(trials: list[dict], feat_dim: int) -> tuple[np.ndarray, np.ndarray]:
    arr = np.concatenate([t["tokens"].reshape(-1, feat_dim) for t in trials], axis=0).astype(np.float64)
    return arr.mean(0).astype(np.float32), np.maximum(arr.var(0), 1e-4).astype(np.float32)


def build_features_ebcsn(
    trials: list[dict], src_mu: np.ndarray, src_var: np.ndarray, feat_dim: int,
    n0: float = 4.0, order_mode: str = "chron", perm_seed: int | None = None
) -> np.ndarray:
    src_e2 = (src_var + src_mu ** 2).astype(np.float64)
    by_sub = {}
    for i, t in enumerate(trials):
        by_sub.setdefault(t["subject_id"], []).append(i)
    C = trials[0]["tokens"].shape[1]
    feats = [None] * len(trials)
    rng = random.Random(perm_seed) if (order_mode == "shuf" and perm_seed is not None) else None
    for sid, idxs in sorted(by_sub.items()):
        idxs = sorted(idxs, key=lambda i: trials[i]["trial_idx"])
        if order_mode == "shuf":
            rng.shuffle(idxs)
        sm = np.zeros((C, feat_dim), dtype=np.float64)
        sq = np.zeros((C, feat_dim), dtype=np.float64)
        for step, i in enumerate(idxs, start=1):
            t = trials[i]
            sm += t["tr_mean"]
            sq += t["tr_sq"]
            denom = float(n0) + float(step)
            mu = (float(n0) * src_mu[None, :] + sm) / denom
            e2 = (float(n0) * src_e2[None, :] + sq) / denom
            sd = np.sqrt(np.maximum(e2 - mu * mu, 0.05 * src_var[None, :])).astype(np.float32)
            x = np.clip((t["tokens"] - mu.astype(np.float32)[None, :, :]) / sd[None, :, :], -6.0, 6.0)
            feats[i] = x.mean(axis=0).ravel().astype(np.float32)
    return np.stack(feats, axis=0)


def eval_trial_metrics(trial_meta: list[dict], seg_probs: np.ndarray, col: str) -> tuple[float, float, float, list[float]]:
    tr_probs = []
    pos = 0
    by_sub = {}
    for t in trial_meta:
        n_s = t["n_seg"]
        pr = float(np.mean(seg_probs[pos:pos + n_s]))
        pos += n_s
        tr_probs.append(pr)
        by_sub.setdefault(t["subject_id"], []).append((int(t[col]), pr))
    baccs, aucs = [], []
    all_p = np.asarray(tr_probs, dtype=float)
    pos_rate = float((all_p >= 0.5).mean()) if len(all_p) else 0.5
    for sid, pairs in by_sub.items():
        y = np.array([a for a, _ in pairs], dtype=int)
        p = np.array([b for _, b in pairs], dtype=float)
        if len(np.unique(y)) < 2:
            continue
        baccs.append(float(balanced_accuracy_score(y, (p >= 0.5).astype(int)) * 100.0))
        aucs.append(float(roc_auc_score(y, p)))
    return (float(np.mean(baccs)) if baccs else 50.0, float(np.mean(aucs)) if aucs else 0.5, pos_rate, tr_probs)


class LazyDatasetStore:
    """Caches float16 pre-sliced end-aligned 10s segments for ONE dataset tag at a time (~1-2.3 GB/worker)."""
    def __init__(self, unl_df: pd.DataFrame, locked_subs: set):
        self.unl_df = unl_df
        self.locked_subs = locked_subs
        self.cur_tag = None
        self.segs_by_key = {}
        self.n_ch = 0

    def load(self, tag: str):
        if self.cur_tag == tag:
            return
        self.segs_by_key.clear()
        gc.collect()
        cfg = {
            "deap_128":    ("deap",  CACHE_128_DIR / "deap_clean.h5",              "eeg",    1280, False),
            "faced30_128": ("faced", CACHE_128_DIR / "faced_clean.h5",             "eeg",    1280, False),
            "faced12_128": ("faced", CACHE_128_DIR / "faced_12ch_strict_128hz.h5", "eeg",    1280, False),
            "deap_200":    ("deap",  CACHE_200_DIR / "deap_200hz.h5",              "eeg",    2000, True),
            "faced30_200": ("faced", CACHE_200_DIR / "faced_200hz.h5",             "eeg_30", 2000, True),
            "faced12_200": ("faced", CACHE_200_DIR / "faced_12ch_strict_200hz.h5", "eeg",    2000, True),
        }[tag]
        ds, h5p, dkey, seg_len, is_cbramod = cfg
        sub_df = self.unl_df[self.unl_df["dataset"] == ds]
        assert len(set(sub_df["subject_id"]) & self.locked_subs) == 0, "LOCKED SUBJECT LEAKAGE IN WORKER!"
        with h5py.File(h5p, "r") as hf:
            tg = hf["trials"]
            for tk in sub_df["trial_key"].values:
                arr = tg[tk][dkey][:].astype(np.float32)
                segs = slice_end_aligned_segments(arr, seg_len=seg_len)
                if is_cbramod:
                    segs = (segs / 100.0).reshape(segs.shape[0], segs.shape[1], 10, 200).astype(np.float16)
                else:
                    segs = segs.astype(np.float16)
                self.segs_by_key[tk] = segs
        self.n_ch = next(iter(self.segs_by_key.values())).shape[1]
        self.cur_tag = tag


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================================================================
# 3. SINGLE-JOB TRAINER (Lean Float16 CPU -> GPU Float32; No Duplicate Copies!)
# =========================================================================
def run_single_job(job: dict, store: LazyDatasetStore, unl_df: pd.DataFrame, splits: dict, device: torch.device) -> dict:
    model_name = job["model"]
    suite = job["suite"]
    ds = job["dataset"]
    tgt = job["target"]
    col = job["col"]
    cell_id = job["cell_id"]
    orig_seed = int(job["seed"])

    is_cb = (model_name == "CBraMod_FT")
    if ds == "deap":
        tag = "deap_200" if is_cb else "deap_128"
    elif suite == "HW_12ch_strict":
        tag = "faced12_200" if is_cb else "faced12_128"
    else:
        tag = "faced30_200" if is_cb else "faced30_128"
    store.load(tag)
    n_ch = store.n_ch

    # Partition into ONLY 3 disjoint/lean sets: inner_train, inner_val, full-session test (no redundant X_tr_all or X_te_eval!)
    ds_df = unl_df[unl_df["dataset"] == ds].sort_values(["subject_id", "trial_idx"]).reset_index(drop=True)
    if suite == "LOPMO_4x4":
        cell = next(c for c in splits["lopmo_4x4"][f"{ds}_{tgt}"]["cells"] if c["cell_id"] == cell_id)
        it_subs, iv_subs, te_subs = set(cell["inner_train_subs"]), set(cell["inner_val_subs"]), set(cell["test_subs"])
        tr_clips, te_clips = set(cell["train_clips"]), set(cell["test_clips"])
        df_it = ds_df[ds_df["subject_id"].isin(it_subs) & ds_df["stim_id"].isin(tr_clips) & (ds_df[col] >= 0)]
        df_iv = ds_df[ds_df["subject_id"].isin(iv_subs) & ds_df["stim_id"].isin(tr_clips) & (ds_df[col] >= 0)]
        df_te_full = ds_df[ds_df["subject_id"].isin(te_subs)]
    else:
        hw = splits["hw_shift"]
        it_subs, iv_subs, te_subs = set(hw["inner_train_subs"]), set(hw["inner_val_subs"]), set(hw["test_subs"])
        te_clips = None
        df_it = ds_df[ds_df["subject_id"].isin(it_subs) & (ds_df[col] >= 0)]
        df_iv = ds_df[ds_df["subject_id"].isin(iv_subs) & (ds_df[col] >= 0)]
        df_te_full = ds_df[ds_df["subject_id"].isin(te_subs) & (ds_df[col] >= 0)]

    def _pack_fp16(df_sub: pd.DataFrame):
        recs, segs_l, ys_l = [], [], []
        for r in df_sub.itertuples(index=False):
            sg = store.segs_by_key[r.trial_key]  # already float16!
            recs.append({
                "trial_key": r.trial_key, "subject_id": r.subject_id, "trial_idx": int(r.trial_idx),
                "stim_id": int(r.stim_id), "n_seg": int(sg.shape[0]), col: int(getattr(r, col)),
            })
            segs_l.append(sg)
            ys_l.append(np.full(sg.shape[0], int(getattr(r, col)), dtype=np.int64))
        X_fp16 = torch.from_numpy(np.concatenate(segs_l, axis=0))  # stays float16 on CPU!
        y_arr = np.concatenate(ys_l, axis=0)
        del segs_l, ys_l
        return recs, X_fp16, y_arr

    recs_it, X_it_fp16, y_it = _pack_fp16(df_it)
    recs_iv, X_iv_fp16, _ = _pack_fp16(df_iv)
    recs_te_full, X_te_full_fp16, _ = _pack_fp16(df_te_full)
    y_it_t = torch.from_numpy(y_it)

    # For 128 Hz models, compute per-channel mean/std strictly from inner_train in float64 chunks -> apply on GPU per batch!
    ch_mu_g, ch_sd_g = None, None
    if not is_cb:
        s_sum = np.zeros(n_ch, dtype=np.float64)
        s_sq = np.zeros(n_ch, dtype=np.float64)
        n_el = 0
        for s in range(0, X_it_fp16.shape[0], 512):
            blk = X_it_fp16[s:s + 512].numpy().astype(np.float64)
            s_sum += blk.sum(axis=(0, 2))
            s_sq += (blk * blk).sum(axis=(0, 2))
            n_el += blk.shape[0] * blk.shape[2]
        mu_c = s_sum / max(1, n_el)
        sd_c = np.sqrt(np.maximum(s_sq / max(1, n_el) - mu_c * mu_c, 1e-8))
        ch_mu_g = torch.tensor(mu_c, dtype=torch.float32, device=device).view(1, n_ch, 1)
        ch_sd_g = torch.tensor(np.maximum(sd_c, 1e-4), dtype=torch.float32, device=device).view(1, n_ch, 1)

    def _to_gpu_batch(x_cpu_fp16: torch.Tensor) -> torch.Tensor:
        xb = x_cpu_fp16.to(device=device, dtype=torch.float32, non_blocking=True)
        if ch_mu_g is not None:
            xb = torch.clamp((xb - ch_mu_g) / ch_sd_g, -10.0, 10.0)
        return xb

    n_pos = max(1, int((y_it == 1).sum()))
    n_neg = max(1, int((y_it == 0).sum()))
    cls_w = torch.tensor([len(y_it) / (2.0 * n_neg), len(y_it) / (2.0 * n_pos)], dtype=torch.float32, device=device)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    bs = 32 if is_cb else 64
    max_epochs, patience = 30, 6
    N_it = X_it_fp16.shape[0]
    steps_per_epoch = max(1, math.ceil(N_it / bs))

    # FIX 5: Strictly "rerun ONCE" with this seed's assigned unused spare from [3141, 2718, 1618]
    spare_idx = PRIMARY_SEEDS.index(orig_seed) if orig_seed in PRIMARY_SEEDS else 0
    seed_attempts = [orig_seed, SPARE_SEEDS[spare_idx]]
    used_seed, substituted, sub_reason, all_attempts_failed = orig_seed, False, "", False
    best_state = None
    best_val_bacc, best_val_auc, best_ep = -1.0, -1.0, 0
    net = None

    for att_i, cur_seed in enumerate(seed_attempts):
        is_last_attempt = (att_i == len(seed_attempts) - 1)
        set_all_seeds(cur_seed)
        if model_name == "EEGNet82":
            net = EEGNet82(n_ch).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
            step_sched_per_batch = False
            feat_dim = 64
        elif model_name == "EEGConformer":
            net = EEGConformer(n_ch).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
            step_sched_per_batch = False
            feat_dim = 40
        elif model_name == "CBraMod_FT":
            net = build_cbramod_ft().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=5e-2)
            # FIX 4: Exact per-step 1-epoch linear warmup + cosine annealing over remaining epochs!
            total_steps = max_epochs * steps_per_epoch
            warmup_steps = steps_per_epoch
            def _cb_lr_lambda(step_idx: int) -> float:
                if step_idx < warmup_steps:
                    return float(step_idx + 1) / float(max(1, warmup_steps))
                prog = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
                return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_cb_lr_lambda)
            step_sched_per_batch = True
            feat_dim = 200
        else:
            raise ValueError(f"Unknown model: {model_name}")

        criterion = nn.CrossEntropyLoss(weight=cls_w)
        best_state = None
        best_val_bacc, best_val_auc, best_val_pos, best_ep = -1.0, -1.0, 0.5, 0
        no_imp = 0
        hit_nan = False

        for ep in range(1, max_epochs + 1):
            net.train()
            perm = torch.randperm(N_it)
            for s in range(0, N_it, bs):
                idx = perm[s:s + bs]
                xb = _to_gpu_batch(X_it_fp16[idx])
                yb = y_it_t[idx].to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits = net(xb)
                    loss = criterion(logits, yb)
                if not torch.isfinite(loss):
                    hit_nan = True
                    break
                loss.backward()
                if is_cb:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                if step_sched_per_batch:
                    sched.step()
            if hit_nan:
                break
            if not step_sched_per_batch:
                sched.step()

            # Inner-validation evaluation (per-subject BAcc + tie-breaker AUC)
            net.eval()
            iv_probs_l = []
            with torch.no_grad():
                for s in range(0, X_iv_fp16.shape[0], bs * 2):
                    xb = _to_gpu_batch(X_iv_fp16[s:s + bs * 2])
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                        pr = torch.softmax(net(xb).float(), dim=-1)[:, 1]
                    iv_probs_l.append(pr.cpu().numpy())
            iv_seg_p = np.concatenate(iv_probs_l, axis=0)
            if not np.all(np.isfinite(iv_seg_p)):
                hit_nan = True
                break
            vb, va, vpos, _ = eval_trial_metrics(recs_iv, iv_seg_p, col)

            improved = (vb > best_val_bacc + 1e-6) or (abs(vb - best_val_bacc) <= 1e-6 and va > best_val_auc + 1e-6)
            if improved:
                best_val_bacc, best_val_auc, best_val_pos, best_ep = vb, va, vpos, ep
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

        collapsed = (best_state is None) or (best_val_bacc <= 50.0 and (best_val_pos <= 0.0 or best_val_pos >= 1.0))
        if (not hit_nan) and (not collapsed):
            used_seed = cur_seed
            if att_i > 0:
                substituted = True
            del opt, sched
            break
        else:
            reason = "NaN_Inf" if hit_nan else f"Collapse(val_bacc={best_val_bacc:.2f},pos={best_val_pos:.2f})"
            sub_reason = f"{sub_reason};{cur_seed}:{reason}".strip(";")
            if not is_last_attempt:
                del net, opt, sched
                net = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            else:
                # FIX 1: Keep `net` alive on final attempt, load `best_state` if available, flag `all_attempts_failed`!
                used_seed = cur_seed
                substituted = True
                all_attempts_failed = True
                if best_state is None:
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                del opt, sched

    assert net is not None and best_state is not None
    net.load_state_dict(best_state, strict=True)
    net.eval()

    def _infer_probs_and_penult(X_fp16: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        p_l, e_l = [], []
        with torch.no_grad():
            for s in range(0, X_fp16.shape[0], bs * 2):
                xb = _to_gpu_batch(X_fp16[s:s + bs * 2])
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    pen = net.extract_penultimate(xb)
                    lg = net.classifier(pen)
                p_l.append(torch.softmax(lg.float(), dim=-1)[:, 1].cpu().numpy())
                e_l.append(pen.float().cpu().numpy())
        return np.concatenate(p_l, axis=0), np.concatenate(e_l, axis=0)

    # Single inference pass over `X_te_full` serves BOTH AsPublished AND Stage-2 Calibrated!
    te_full_seg_p, pen_te_full = _infer_probs_and_penult(X_te_full_fp16)

    # --- 1. AS-PUBLISHED OUTER-TEST PREDICTIONS (sliced from `te_full_seg_p`!) ---
    aspub_rows = []
    pos = 0
    for r in recs_te_full:
        n_s = r["n_seg"]
        seg_slice = te_full_seg_p[pos:pos + n_s]
        pos += n_s
        in_eval = (r[col] >= 0) and (te_clips is None or r["stim_id"] in te_clips)
        if in_eval:
            aspub_rows.append({
                "model": model_name, "variant": "AsPublished", "suite": suite, "dataset": ds, "target": tgt,
                "seed": orig_seed, "used_seed": used_seed, "perm_idx": 0, "cell_id": cell_id,
                "subject_id": r["subject_id"], "trial_key": r["trial_key"],
                "stim_id": r["stim_id"], "y": int(r[col]), "prob": float(np.mean(seg_slice)),
            })

    # --- 2. STAGE-2 CALIBRATED VARIANT (`pen_it + pen_iv` -> zero X_tr_all RAM copy!) ---
    _, pen_it = _infer_probs_and_penult(X_it_fp16)
    _, pen_iv = _infer_probs_and_penult(X_iv_fp16)
    recs_tr_all = recs_it + recs_iv
    pen_tr_all = np.concatenate([pen_it, pen_iv], axis=0)
    del pen_it, pen_iv

    def _to_token_trials(recs: list[dict], pen_mat: np.ndarray) -> list[dict]:
        out_l, p_i = [], 0
        for r in recs:
            n_s = r["n_seg"]
            tok = pen_mat[p_i:p_i + n_s][:, None, :].astype(np.float32)  # [n_seg, 1, D]
            p_i += n_s
            out_l.append({**r, "tokens": tok, "tr_mean": tok.mean(0), "tr_sq": (tok ** 2).mean(0)})
        return out_l

    tr_tok_trials = _to_token_trials(recs_tr_all, pen_tr_all)
    te_tok_full = _to_token_trials(recs_te_full, pen_te_full)
    del pen_tr_all, pen_te_full

    src_mu, src_var = fit_source_prior(tr_tok_trials, feat_dim)
    y_tr_all = np.array([t[col] for t in tr_tok_trials], dtype=int)

    cal_rows = []
    order_mode = "shuf" if (suite == "LOPMO_4x4" and ds == "faced") else "chron"
    perm_pairs = list(zip(TRAIN_PERM_SEEDS, TEST_PERM_SEEDS)) if order_mode == "shuf" else [(None, None)]

    for perm_i, (tr_sd, te_sd) in enumerate(perm_pairs):
        X_tr_eb = build_features_ebcsn(tr_tok_trials, src_mu, src_var, feat_dim=feat_dim, n0=4.0, order_mode=order_mode, perm_seed=tr_sd)
        X_te_eb_full = build_features_ebcsn(te_tok_full, src_mu, src_var, feat_dim=feat_dim, n0=4.0, order_mode=order_mode, perm_seed=te_sd)

        if suite == "LOPMO_4x4":
            keep = [i for i, t in enumerate(te_tok_full) if t["stim_id"] in te_clips and t[col] >= 0]
        else:
            keep = [i for i, t in enumerate(te_tok_full) if t[col] >= 0]

        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced"))
        clf.fit(X_tr_eb, y_tr_all)
        probs_cal = clf.predict_proba(X_te_eb_full[keep])[:, 1].astype(np.float32)

        for idx_k, pr in zip(keep, probs_cal):
            r = te_tok_full[idx_k]
            cal_rows.append({
                "model": model_name, "variant": "Calibrated", "suite": suite, "dataset": ds, "target": tgt,
                "seed": orig_seed, "used_seed": used_seed, "perm_idx": perm_i, "cell_id": cell_id,
                "subject_id": r["subject_id"], "trial_key": r["trial_key"],
                "stim_id": r["stim_id"], "y": int(r[col]), "prob": float(pr),
            })

    del net, X_it_fp16, X_iv_fp16, X_te_full_fp16
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "job_id": job["job_id"],
        "meta": {
            "model": model_name, "suite": suite, "dataset": ds, "target": tgt, "cell_id": cell_id,
            "orig_seed": orig_seed, "used_seed": used_seed,
            "substituted": substituted, "all_attempts_failed": all_attempts_failed, "sub_reason": sub_reason,
            "best_epoch": best_ep, "best_val_bacc": best_val_bacc, "best_val_auc": best_val_auc,
        },
        "aspub_rows": aspub_rows,
        "cal_rows": cal_rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue-file", type=str, required=True)
    ap.add_argument("--worker-id", type=int, required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    locked_subs = set(json.loads(LOCK_FILE.read_text(encoding="utf-8"))["faced_subjects"])
    unl_df = pd.read_pickle(RES_DIR / "unlocked_manifest.pkl")
    assert len(set(unl_df["subject_id"]) & locked_subs) == 0, "LEAKAGE IN WORKER MANIFEST!"
    splits = json.loads((PREREG_DIR / "phase1_exact_splits.json").read_text(encoding="utf-8"))
    jobs = json.loads(Path(args.queue_file).read_text(encoding="utf-8"))
    store = LazyDatasetStore(unl_df, locked_subs)

    n_done_by_me = 0
    for job in jobs:
        out_pt = JOBS_DIR / f"{job['job_id']}.pt"
        if out_pt.exists():
            continue
        lock_p = JOBS_DIR / f"{job['job_id']}.lock"
        try:
            fd = os.open(str(lock_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"worker={args.worker_id}\n".encode("utf-8"))
            os.close(fd)
        except FileExistsError:
            continue

        t0 = time.time()
        try:
            if out_pt.exists():
                continue
            payload = run_single_job(job, store, unl_df, splits, device)
            payload["meta"]["elapsed_sec"] = round(time.time() - t0, 2)
            payload["meta"]["worker_id"] = args.worker_id
            tmp_pt = JOBS_DIR / f"{job['job_id']}.pt.tmp.{args.worker_id}"
            torch.save(payload, tmp_pt)
            os.replace(tmp_pt, out_pt)
            n_done_by_me += 1
        except Exception as e:
            err_p = JOBS_DIR / f"{job['job_id']}.ERROR.txt"
            err_p.write_text(f"worker={args.worker_id}\n{type(e).__name__}: {e}\n", encoding="utf-8")
            print(f"[W{args.worker_id} ERROR] {job['job_id']}: {type(e).__name__}: {e}", flush=True)
        finally:
            try:
                lock_p.unlink(missing_ok=True)
            except Exception:
                pass

    print(f"[Worker {args.worker_id}] Finished queue ({n_done_by_me} jobs completed).", flush=True)


if __name__ == "__main__":
    main()
