#!/usr/bin/env python
"""
Standalone 4-Worker CUDA Trainer for Locked-24 Single-Shot Confirmation (`phase1_locked24_worker.py`).
Imports exact pre-registered model classes & EB-CSN functions from `phase1_gpu_worker.py` so there is
ZERO code divergence between Unlocked Phase 1 and Locked-24 Confirmation!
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
RES_DIR = DATA_ROOT / "optionA_phase1_results"
L24_DIR = DATA_ROOT / "optionA_phase1_locked24"
L24_JOBS_DIR = L24_DIR / "jobs"

if str(RES_DIR) not in sys.path:
    sys.path.insert(0, str(RES_DIR))
import phase1_gpu_worker as base_w

TRAIN_PERM_SEEDS = base_w.TRAIN_PERM_SEEDS
TEST_PERM_SEEDS = base_w.TEST_PERM_SEEDS
PRIMARY_SEEDS = base_w.PRIMARY_SEEDS
SPARE_SEEDS = base_w.SPARE_SEEDS


class Faced123Store:
    def __init__(self, df_123: pd.DataFrame):
        self.df_123 = df_123
        self.cur_tag = None
        self.segs_by_key = {}
        self.n_ch = 30

    def load(self, tag: str):
        if self.cur_tag == tag:
            return
        self.segs_by_key.clear()
        gc.collect()
        if tag == "faced30_128":
            h5p, dkey, seg_len, is_cb = CACHE_128_DIR / "faced_clean.h5", "eeg", 1280, False
        elif tag == "faced30_200":
            h5p, dkey, seg_len, is_cb = CACHE_200_DIR / "faced_200hz.h5", "eeg_30", 2000, True
        else:
            raise ValueError(tag)
        with h5py.File(h5p, "r") as hf:
            tg = hf["trials"]
            for tk in self.df_123["trial_key"].values:
                arr = tg[tk][dkey][:].astype(np.float32)
                sg = base_w.slice_end_aligned_segments(arr, seg_len=seg_len)
                if is_cb:
                    sg = (sg / 100.0).reshape(sg.shape[0], sg.shape[1], 10, 200).astype(np.float16)
                else:
                    sg = sg.astype(np.float16)
                self.segs_by_key[tk] = sg
        self.cur_tag = tag


def run_locked24_job(job: dict, store: Faced123Store, df_123: pd.DataFrame, l24_splits: dict, device: torch.device) -> dict:
    model_name = job["model"]
    tgt = job["target"]
    col = job["col"]
    cell_id = job["cell_id"]
    orig_seed = int(job["seed"])
    is_cb = (model_name == "CBraMod_FT")

    store.load("faced30_200" if is_cb else "faced30_128")
    n_ch = 30

    cell = next(c for c in l24_splits["targets"][tgt]["cells"] if c["cell_id"] == cell_id)
    it_subs, iv_subs, te_subs = set(cell["inner_train_subs"]), set(cell["inner_val_subs"]), set(cell["test_subs"])
    tr_clips, te_clips = set(cell["train_clips"]), set(cell["test_clips"])
    assert len(it_subs & te_subs) == 0 and len(iv_subs & te_subs) == 0 and len(tr_clips & te_clips) == 0

    df_it = df_123[df_123["subject_id"].isin(it_subs) & df_123["stim_id"].isin(tr_clips) & (df_123[col] >= 0)]
    df_iv = df_123[df_123["subject_id"].isin(iv_subs) & df_123["stim_id"].isin(tr_clips) & (df_123[col] >= 0)]
    df_te_full = df_123[df_123["subject_id"].isin(te_subs)]

    def _pack_fp16(df_sub: pd.DataFrame):
        recs, segs_l, ys_l = [], [], []
        for r in df_sub.itertuples(index=False):
            sg = store.segs_by_key[r.trial_key]
            recs.append({
                "trial_key": r.trial_key, "subject_id": r.subject_id, "trial_idx": int(r.trial_idx),
                "stim_id": int(r.stim_id), "n_seg": int(sg.shape[0]), col: int(getattr(r, col)),
            })
            segs_l.append(sg)
            ys_l.append(np.full(sg.shape[0], int(getattr(r, col)), dtype=np.int64))
        X_fp16 = torch.from_numpy(np.concatenate(segs_l, axis=0))
        y_arr = np.concatenate(ys_l, axis=0)
        del segs_l, ys_l
        return recs, X_fp16, y_arr

    recs_it, X_it_fp16, y_it = _pack_fp16(df_it)
    recs_iv, X_iv_fp16, _ = _pack_fp16(df_iv)
    recs_te_full, X_te_full_fp16, _ = _pack_fp16(df_te_full)
    y_it_t = torch.from_numpy(y_it)

    ch_mu_g, ch_sd_g = None, None
    if not is_cb:
        s_sum = np.zeros(n_ch, dtype=np.float64)
        s_sq = np.zeros(n_ch, dtype=np.float64)
        n_el = 0
        for s in range(0, X_it_fp16.shape[0], 512):
            blk = X_it_fp16[s:s + 512].numpy().astype(np.float64)
            s_sum += blk.sum(axis=(0, 2)); s_sq += (blk * blk).sum(axis=(0, 2)); n_el += blk.shape[0] * blk.shape[2]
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

    spare_idx = PRIMARY_SEEDS.index(orig_seed) if orig_seed in PRIMARY_SEEDS else 0
    seed_attempts = [orig_seed, SPARE_SEEDS[spare_idx]]
    used_seed, substituted, sub_reason, all_attempts_failed = orig_seed, False, "", False
    best_state, best_val_bacc, best_val_auc, best_ep, net = None, -1.0, -1.0, 0, None

    for att_i, cur_seed in enumerate(seed_attempts):
        is_last = (att_i == len(seed_attempts) - 1)
        base_w.set_all_seeds(cur_seed)
        if model_name == "EEGNet82":
            net = base_w.EEGNet82(n_ch).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
            step_per_batch, feat_dim = False, 64
        elif model_name == "EEGConformer":
            net = base_w.EEGConformer(n_ch).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
            step_per_batch, feat_dim = False, 40
        elif model_name == "CBraMod_FT":
            net = base_w.build_cbramod_ft().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=5e-2)
            total_steps, warmup_steps = max_epochs * steps_per_epoch, steps_per_epoch
            def _cb_lam(step_idx: int) -> float:
                if step_idx < warmup_steps:
                    return float(step_idx + 1) / float(max(1, warmup_steps))
                prog = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
                return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_cb_lam)
            step_per_batch, feat_dim = True, 200
        else:
            raise ValueError(model_name)

        criterion = nn.CrossEntropyLoss(weight=cls_w)
        best_state, best_val_bacc, best_val_auc, best_val_pos, best_ep, no_imp, hit_nan = None, -1.0, -1.0, 0.5, 0, 0, False

        for ep in range(1, max_epochs + 1):
            net.train()
            perm = torch.randperm(N_it)
            for s in range(0, N_it, bs):
                idx = perm[s:s + bs]
                xb = _to_gpu_batch(X_it_fp16[idx])
                yb = y_it_t[idx].to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    loss = criterion(net(xb), yb)
                if not torch.isfinite(loss):
                    hit_nan = True; break
                loss.backward()
                if is_cb:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                if step_per_batch:
                    sched.step()
            if hit_nan:
                break
            if not step_per_batch:
                sched.step()

            net.eval()
            iv_p = []
            with torch.no_grad():
                for s in range(0, X_iv_fp16.shape[0], bs * 2):
                    xb = _to_gpu_batch(X_iv_fp16[s:s + bs * 2])
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                        iv_p.append(torch.softmax(net(xb).float(), dim=-1)[:, 1].cpu().numpy())
            iv_seg_p = np.concatenate(iv_p, axis=0)
            if not np.all(np.isfinite(iv_seg_p)):
                hit_nan = True; break
            vb, va, vpos, _ = base_w.eval_trial_metrics(recs_iv, iv_seg_p, col)
            if (vb > best_val_bacc + 1e-6) or (abs(vb - best_val_bacc) <= 1e-6 and va > best_val_auc + 1e-6):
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
            if not is_last:
                del net, opt, sched; net = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            else:
                used_seed, substituted, all_attempts_failed = cur_seed, True, True
                if best_state is None:
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                del opt, sched

    net.load_state_dict(best_state, strict=True)
    net.eval()

    def _infer(X_fp16: torch.Tensor):
        pl, el = [], []
        with torch.no_grad():
            for s in range(0, X_fp16.shape[0], bs * 2):
                xb = _to_gpu_batch(X_fp16[s:s + bs * 2])
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    pen = net.extract_penultimate(xb)
                    lg = net.classifier(pen)
                pl.append(torch.softmax(lg.float(), dim=-1)[:, 1].cpu().numpy())
                el.append(pen.float().cpu().numpy())
        return np.concatenate(pl, axis=0), np.concatenate(el, axis=0)

    te_full_p, pen_te_full = _infer(X_te_full_fp16)
    aspub_rows, pos = [], 0
    for r in recs_te_full:
        ns = r["n_seg"]
        sl = te_full_p[pos:pos + ns]; pos += ns
        if r[col] >= 0 and r["stim_id"] in te_clips:
            aspub_rows.append({
                "model": model_name, "variant": "AsPublished", "target": tgt, "seed": orig_seed, "used_seed": used_seed,
                "perm_idx": 0, "cell_id": cell_id, "subject_id": r["subject_id"], "trial_key": r["trial_key"],
                "stim_id": r["stim_id"], "y": int(r[col]), "prob": float(np.mean(sl)),
            })

    _, pen_it = _infer(X_it_fp16)
    _, pen_iv = _infer(X_iv_fp16)
    recs_tr_all = recs_it + recs_iv
    pen_tr_all = np.concatenate([pen_it, pen_iv], axis=0)
    del pen_it, pen_iv

    def _to_tok(recs, pmat):
        out, p = [], 0
        for r in recs:
            ns = r["n_seg"]
            tk = pmat[p:p + ns][:, None, :].astype(np.float32); p += ns
            out.append({**r, "tokens": tk, "tr_mean": tk.mean(0), "tr_sq": (tk ** 2).mean(0)})
        return out

    tr_toks = _to_tok(recs_tr_all, pen_tr_all)
    te_toks = _to_tok(recs_te_full, pen_te_full)
    del pen_tr_all, pen_te_full
    src_mu, src_var = base_w.fit_source_prior(tr_toks, feat_dim)
    y_tr_all = np.array([t[col] for t in tr_toks], dtype=int)

    cal_rows = []
    for perm_i, (tr_sd, te_sd) in enumerate(zip(TRAIN_PERM_SEEDS, TEST_PERM_SEEDS)):
        X_tr_eb = base_w.build_features_ebcsn(tr_toks, src_mu, src_var, feat_dim, 4.0, "shuf", tr_sd)
        X_te_eb = base_w.build_features_ebcsn(te_toks, src_mu, src_var, feat_dim, 4.0, "shuf", te_sd)
        keep = [i for i, t in enumerate(te_toks) if t["stim_id"] in te_clips and t[col] >= 0]
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced"))
        clf.fit(X_tr_eb, y_tr_all)
        probs_c = clf.predict_proba(X_te_eb[keep])[:, 1].astype(np.float32)
        for idx_k, pr in zip(keep, probs_c):
            r = te_toks[idx_k]
            cal_rows.append({
                "model": model_name, "variant": "Calibrated", "target": tgt, "seed": orig_seed, "used_seed": used_seed,
                "perm_idx": perm_i, "cell_id": cell_id, "subject_id": r["subject_id"], "trial_key": r["trial_key"],
                "stim_id": r["stim_id"], "y": int(r[col]), "prob": float(pr),
            })

    del net, X_it_fp16, X_iv_fp16, X_te_full_fp16
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "job_id": job["job_id"],
        "meta": {
            "model": model_name, "target": tgt, "cell_id": cell_id, "orig_seed": orig_seed, "used_seed": used_seed,
            "substituted": substituted, "all_attempts_failed": all_attempts_failed, "sub_reason": sub_reason,
            "best_epoch": best_ep, "best_val_bacc": best_val_bacc, "best_val_auc": best_val_auc,
        },
        "aspub_rows": aspub_rows, "cal_rows": cal_rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue-file", type=str, required=True)
    ap.add_argument("--worker-id", type=int, required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df_123 = pd.read_pickle(L24_DIR / "faced_123_manifest.pkl")
    l24_splits = json.loads((L24_DIR / "locked24_exact_splits.json").read_text(encoding="utf-8"))
    jobs = json.loads(Path(args.queue_file).read_text(encoding="utf-8"))
    store = Faced123Store(df_123)

    n_done = 0
    for job in jobs:
        out_pt = L24_JOBS_DIR / f"{job['job_id']}.pt"
        if out_pt.exists():
            continue
        lock_p = L24_JOBS_DIR / f"{job['job_id']}.lock"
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
            payload = run_locked24_job(job, store, df_123, l24_splits, device)
            payload["meta"]["elapsed_sec"] = round(time.time() - t0, 2)
            payload["meta"]["worker_id"] = args.worker_id
            tmp_pt = L24_JOBS_DIR / f"{job['job_id']}.pt.tmp.{args.worker_id}"
            torch.save(payload, tmp_pt)
            os.replace(tmp_pt, out_pt)
            n_done += 1
        except Exception as e:
            (L24_JOBS_DIR / f"{job['job_id']}.ERROR.txt").write_text(f"worker={args.worker_id}\n{type(e).__name__}: {e}\n", encoding="utf-8")
            print(f"[W{args.worker_id} ERROR] {job['job_id']}: {type(e).__name__}: {e}", flush=True)
        finally:
            try:
                lock_p.unlink(missing_ok=True)
            except Exception:
                pass
    print(f"[L24 Worker {args.worker_id}] Finished ({n_done} jobs).", flush=True)


if __name__ == "__main__":
    main()
