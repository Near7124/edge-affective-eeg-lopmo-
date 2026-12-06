# Reproducibility Package — Edge Affective EEG Decoding under Strict LOPMO

## 1. Immutable Pre-Registration & Audit Chain (SHA-256)
- `PHASE1_PREREGISTRATION.json`: `4dd8f4094bf9dbfae704b8f2b7d5bd83236562dbac8c6bd090abab208788b987`
- `PHASE1_PREREGISTRATION_AMENDMENT_1.json`: `45e10e69161ced6ee167d7a8b53399a62b0a24d77f8c01014c6e3cf9b823691d`
- `PHASE1_PREREGISTRATION_AMENDMENT_2.json`: `1715f5bfb77dd0da3d2cc149ca5c66ce7de01ce5ae700162f0f1f5b8adb90081` (LF: `a03e16393ecc585b19a76c38c06d83ef6832df9084f2032eae3abe6736d292ab`)
- `PHASE1_POSTHOC_SENSITIVITY_NOTE_1.json`: `ae2bbad00b5e1ece779669d998ed05fd51c51cf16452169e565b2e78a15e12f0`

## 2. End-to-End Execution Order (Cache Construction -> Holdout Confirmation -> Profiling)
1. **Cache Builder (`01_build_unified_128hz_cache.ipynb`):** Builds `unified_cache_v1/deap_clean.h5`, `faced_clean.h5`, and `master_manifest.csv` (`128 Hz`, 18-dim spectral/Hjorth tokens).
2. **Holdout Freeze (`06_freeze_locked24_holdout.ipynb`):** Locks the 24 stratified FACED test subjects (`LOCKED_TEST_SUBJECTS.json`, sealed prior to Phase-1 training).
3. **Pre-Phase-1 Preparation (`07_phase1_subject_and_split_prep.ipynb`):** Verifies the 99 unlocked FACED and 32 DEAP subjects (`phase1_verified_subjects.json`).
4. **200 Hz Cache & Pre-Registration Freeze (`08_phase1_prereg_and_200hz_cache_v2.ipynb`):** Builds `unified_cache_200hz/` (`0.3–75 Hz`, `200 Hz`) and hashes `PHASE1_PREREGISTRATION.json`.
5. **12-Ch Symmetry & `sub-030` Forensic Audit (`08b_pretrain_12ch_symmetry_and_causal_guard.ipynb`):** Diagnoses session-long railed channels on `faced_sub-030` and hashes Amendment 1.
6. **Filter-First Causal Guard & Shared 12-Ch Rebuild (`08c_causal_guard_fix_12ch_mask_and_amendment2_v2.ipynb`):** Eliminates 358 channel-mask mismatches (`358 -> 0`), passes 16/16 Holm-corrected causal-vs-zero-phase equivalence checks (`sub-030` included), and hashes Amendment 2.
7. **Unlocked Phase-1 Primary & Secondary Training (`09_phase1_complete_gpu_training_v2.ipynb`):** Executes Stage 1 (`FrozenEdge` & `CBraMod_Probe`) + `774` deep GPU jobs (`EEGNet82`, `EEGConformer`, `CBraMod_FT` across 11 suites) and outputs the official Primary NI Verdict (`phase1_master_unlocked_report.txt`).
8. **Single-Shot Locked-24 Confirmation & Post-Hoc Defenses (`10_phase1_locked24_sanity_and_device_profiling_v2.ipynb`):** Executes `108` Locked-24 GPU jobs + Stage 1 (estimation only, sealed via `LOCKED24_ALREADY_RUN.flag`), followed by post-hoc convergence audit (6A), DEAP failure sensitivity (6B), and two-arm native 9-class `CBraMod` sanity check (6C).
9. **Post-Hoc `CBraMod_AllPatch` Sensitivity (`11_posthoc_cbramod_allpatch_and_torchfree_profiler_v2.ipynb`):** Executes `96` GPU jobs with the official 125.3M flattened head under identical Phase-1 hyperparameters (`posthoc_allpatch_sensitivity_report.txt`).
10. **Final Pre-Writing Compute, Device & Reproducibility Audit (`12_final_prewriting_macs_pc_v3_and_prereg_audit_v2.ipynb`):** Verifies `.gitattributes` and the 4-document SHA-256 chain, computes hardware-independent FLOPs/MACs (`count_all_macs_flops_v2.py`), runs 3 x 10s isolated profiling (`profile_embedded_devices_v3_1.py`), and exports `master_compute_and_device_table_v2.csv`.

## 3. Target Hardware Scope
- **Designed for embedded/edge deployment** (NVIDIA Jetson Orin NX, Raspberry Pi, Android mobile).
- **Empirically profiled on:** Windows x64 workstation (`13th Gen Intel(R) Core(TM) i9-13900K`, `127.77 GB` RAM; `NVIDIA GeForce RTX 4080 SUPER`) and Android ARM64 smartphone (`CPH2579 | 15 | CPH257922364_15.0.0.2000(EX01) | 8 | Python 3.14.10 | numpy 2.5.5 scipy 1.18.1` via Termux).
