# Confirmatory pipeline: build plan (2026-10-17)

**Status.** Plan for review. Nothing here has been trained, run for inference, timed or calibrated. The plan builds the pipeline bottom-up, and each layer is tested on synthetic data before the next one starts. Components whose specification depends on an open protocol decision get explicit configuration placeholders and refuse confirmatory use. Nothing open has been given a default. The capability-by-capability state is in `confirmatory_pipeline_checklist.md`.

## 1. Done

| Layer | Module | What it does | Spec source | Tests |
|---|---|---|---|---|
| 0. Protocol and data identity | `ml/eval/protocol.py`, `caselists.py`, `runs.py`, `docs/research/case_lists.json` | register; ID-only partition; hold-out lock (B1a, approved); access guard; freeze gate | S13, D1, B1a | existing suite |
| 1. Model and recipe | `ml/train/recipe.py`, `model.py`, `loss.py`, `optim.py` | 3D U-Net ported verbatim from the training notebook §12; CE + foreground soft-Dice loss (§13.1); AdamW and polynomial decay (§15.1–15.2). Every recipe value comes from the legacy run's `config.json` (SHA-256 pinned) | legacy recipe, held fixed (draft §III-A, MR-10); S6 replaces early stopping | `tests/test_train_model.py`: 18,774,756 parameters; state dict and forward pass identical to the independent transcription in `backend/scripts/notebook_reference.py`; the legacy checkpoint loads strictly and reproduces its stored compatibility fingerprint (`af663316e8bd`); recipe values equal `config.json` (external) |
| 2. Run infrastructure | `ml/train/runtime.py`, `checkpoints.py`, `config.py` | seeding (notebook §1.3); per-epoch worker seeds; canonical config SHA-256; environment lock (interpreter, accelerator, every package, hash). Checkpoints are saved atomically and SHA-256-hashed into an append-only manifest. Loading refuses an unlisted, altered or incompatible file and restores the model, optimiser, scheduler, scaler, every RNG and the loader position. Resumes are logged as run-history events. `RunConfig` records each arm's protocol dependencies and their statuses, and refuses confirmatory use while any is open | B5 (PROPOSED, used as development defaults), S6 | `tests/test_train_runtime.py` |
| 2b. Sequence dropout | `ml/train/sampler.py` `SequenceDropout` | p from the register; per sample; independent per sequence; redraw if all four drop; zeroed after normalisation | S4 (APPROVED) | the drop rate matches the redraw-adjusted rate; all four are never dropped |
| 7. Tier-1 statistics | `ml/eval/hypotheses.py` | H1 (sequence contrast *d*, Holm over 3 regions, decided on ET and TC); H2 (intersection–union of non-inferiority × 3 and worst-decile gain × 3); H3 (pooled AURC differences against entropy). All bootstraps resample patients | S1, S2, S5, S9 | `tests/test_hypotheses.py` |

## 1b. Done: plan steps 1–3 (2026-10-17, synthetic tests only)

| Step | Module | What it does | Tests |
|---|---|---|---|
| 3a–3d | `ml/train/data.py` | `GuardedCaseSource` calls `check_case_access` for all of its IDs before any file is opened, and refuses IDs outside that set. Training, validation and development sources cannot take an approval reference, so the hold-out stays closed to them after a freeze. Preprocessing (§8.3), patch sampling (§9.2) and the baseline augmenter (§10) are verbatim ports. `PreprocessedCache` is keyed by case, preprocessing fingerprint and input-file hashes. `PatchDataset` reseeds streams per (seed, epoch, worker), which fixes MR-13. S4 dropout is applied last, so dropped channels stay exactly 0. M2 and M3 are refused (S10). | `tests/test_train_data.py`: preprocessing identical to the independent transcription; guard refusal before any read; foreground rate 0.66; sagittal-only flips; per-epoch streams; cache reuse and rebuild |
| 4 | `ml/train/trainer.py` | Ported loop: AMP on CUDA only, accumulation 4, gradient clip 12, final epoch (S6; validation for monitoring only), `epochs.csv` (wall time, learning rate, losses, device, peak memory), a hashed checkpoint every epoch, a resume that restores every state, and a run record persisted at each transition. A confirmatory run is refused before anything is written, and also needs the recipe and the drawn case lists. | `tests/test_trainer.py`: an interrupted-then-resumed run is **bit-identical** to an uninterrupted one; a different configuration or a finished run cannot reuse a directory |
| 5a | `ml/eval/inference.py` | Sliding window, Gaussian kernel, CC filter (< 50 voxels), 3 → 4 mapping and crop restoration, ported verbatim (fp32, identity pass) | identical output to the independent transcription |
| 5b–5c | `ml/eval/evaluate.py` | Per authorised case and condition: degrade (raw, in-mask; `ml.augment.degrade`), preprocess, predict, then whole-region (S12) and lesion-wise (S8, S8a) metrics. Rows are labelled `development` with provenance (checkpoint SHA, input SHA, degradation seed, inference time). The table must pass `validate_per_case` before the CSV is written. The sidecar manifest holds hashes, dependency statuses, inference settings and the environment, but no IDs. Confirmatory evaluation is refused (open decisions; not frozen). | `tests/test_inference_evaluate.py`: end to end on synthetic cases with a stub model (a removed T1 empties the prediction; noise records its seed); hold-out and confirmatory refusals; nothing written when validation fails |
| 8 (part) | trainer run directory; evaluation manifest | Run configuration and SHA-256, environment lock, run record, checkpoint manifest; evaluation manifests | as above |

## 2. Next, in dependency order

The rows for steps 3a–3d, 4, 5a and 5c below are now done (§1b); they are kept as written for the record.

| Step | Component | Notebook source | Needs (open decisions) | Tests before use |
|---|---|---|---|---|
| 3a | Preprocessing: foreground z-score, foreground bounding-box crop with a 4-voxel margin | §8.3 | none | parity with `backend/scripts/notebook_reference.py` on synthetic volumes |
| 3b | Patch sampler: 128³, foreground oversampling 0.66, padding | §9.2 | none | sampled patches contain foreground at the stated rate; deterministic per worker seed |
| 3c | Baseline augmenter: sagittal flip, rotation, scale, gamma, intensity shift, noise, with the recipe probabilities | §10 | none | the transform distribution matches the recipe; no anterior–posterior or superior–inferior flips |
| 3d | Dataset and cache. **Reads images**, so it calls `check_case_access` with the training IDs before any read | §11 | none | guard refusal when one hold-out ID is requested; the cache key includes the preprocessing fingerprint |
| 3e | Degradation augmentation for M2 and M3 | — | **S10** (graded probability PROPOSED; M3 swap / contrast-absent probability UNRESOLVED; how the draws combine is unspecified); **S7** degradation levels PROPOSED; **B4** order and seeding PROPOSED | blocked: `DegradationAugmentation` refuses to resolve |
| 4 | Training loop: AMP, accumulation 4, gradient clip 12, final epoch (S6), per-epoch timing log (CP-01), a checkpoint every epoch, `RunRecord` transitions persisted | §15.5, §17 | **D2** for confirmatory runs (development runs take an explicit epoch count) | tiny overfit on a synthetic volume; an interrupted epoch resumed from a checkpoint reproduces the sampler draws |
| 5a | Inference: sliding window (128³, overlap 0.5, Gaussian σ 0.125), CC filter (≥ 50 voxels per label), restoration to the original space | §16.1, §19, §20.1, §21.1 | none | parity with the backend and the notebook reference on synthetic volumes and a stub model |
| 5b | Condition application at evaluation time (`ml.augment.degrade`) | — | **S7** levels (PROPOSED) for confirmatory evaluation | condition seeds deterministic; background preserved |
| 5c | Evaluation script. `check_case_access` comes first; hold-out access is refused until the freeze is verified. Then, per (run, cohort, condition): load, degrade, preprocess, infer, then `score_case` + `score_case_lesionwise` → `merge_case_rows`, with provenance (checkpoint SHA, list hashes, conventions). `validate_per_case` must pass before any CSV is written | — | S7 for the grid; nothing for clean evaluation | end-to-end on synthetic volumes in a temporary directory |
| 6 | Detectors: entropy, TTA disagreement, 3-seed ensemble disagreement, TC-volume CV, written to `detectors/*.csv` | — | **S11** (entropy band, PROPOSED); **S3** (TTA passes and transforms, PROPOSED; cost from the timing pilot) | determinism (same input → the same 8 TTA inputs); scores on a synthetic softmax |
| 8 | Run manifest per run: `RunRecord`, config SHA-256, case-list hashes, checkpoint manifest, environment lock, output hashes | — | none | round trip |
| 9 | Timing pilot, on training and validation data only | — | authorisation | sets D2 and the S3 cost; its checkpoints are discarded |
| 10 | B1 (nnU-Net), B2, B3 baselines | — | D-07 budget; B3 augmentation unspecified | — |

## 3. Decisions that block confirmatory execution (not resolved here)

| Decision | Register keys | What it blocks |
|---|---|---|
| D2 epoch budget | `epoch_budget` (UNRESOLVED) | every confirmatory training run (`RunConfig` gate) and the learning-rate schedule |
| S10 augmentation probabilities | `degradation_aug_probability` (PROPOSED), `m3_swap_contrast_absent_aug_probability` (UNRESOLVED) | M2 and M3 training |
| S10, combination rule (no register key yet) | — | M3: whether the graded, swap / contrast-absent and dropout draws are independent, and in what order they apply |
| S7 corruption levels | `noise_*`, `blur_*`, `bias_field_*`, `ghosting_*` (PROPOSED) | the M2 / M3 augmentation values and the confirmatory evaluation grid |
| B4 degradation implementation | `degradation_order`, `degradation_seed`, `absent_definition` (PROPOSED) | degradation in training and evaluation |
| S3 TTA and ensemble | `tta_*`, `ensemble_size` (PROPOSED) | the TTA and ensemble detectors |
| S11 entropy band | `entropy_band_voxels`, `entropy_signal` (PROPOSED) | the entropy detector (H3's baseline) |
| **New: p-value convention for bootstrap tests** (no register key yet; proposal in `bootstrap_pvalue_proposal.md`, PROPOSED, not implemented) | — | H3's decision (Holm over 2) and H2's per-region "partially supported" claims (Holm over 3). `hypotheses.py` returns `BOOTSTRAP_P_BLOCKER` for these, and H3's decision is `None` |
| B5 seeds | `training_seeds`, `worker_seeding` (PROPOSED) | confirmatory runs (gate); used as development defaults |
| Resume policy (§6.3) | not in the register | freeze coverage |
| D-07 B1 budget | not in the register | the nnU-Net baseline |
| Freeze bundles | B1 (`test_access_control`, `freeze_tag`), B2, B3, B6, D3a, D3b | the freeze |

## 4. Safeguards that stay in force

- **Hold-out.** It stays inaccessible: any read of case data goes through `check_case_access`, which refuses every hold-out ID until `verify_freeze` passes. Training, calibration and development use `case_lists/training.csv` and `validation.csv` only.
- **Confirmatory gate.** `RunConfig(purpose="confirmatory").require_confirmatory_ready()` refuses while any dependency is open. Development runs are labelled as such in their configuration hash.
- **Unresolved decisions.** No defaults: `epochs=None`, and `DegradationAugmentation()` holds `None` fields.
