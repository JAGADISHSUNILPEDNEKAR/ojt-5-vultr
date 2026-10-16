# Assessing nnU-Net Generalization across Brain Tumor Populations in BraTS-GoAT 2026

| | |
|---|---|
| **Our reference no.** | [44] |
| **Authors** | Tristan Kirscher, Vivian Metzger, Philippe Meyer, Xavier Coubez (ICube, CNRS / University of Strasbourg; Institut de Cancérologie Strasbourg Europe) |
| **Venue** | *arXiv:2609.15524* (v1, 14 Sep 2026). **Preprint** (BraTS-GoAT 2026 participant paper). |
| **Link** | [arXiv](https://arxiv.org/abs/2609.15524) · code: [github.com/Kirscher/BraTS2026](https://github.com/Kirscher/BraTS2026) |
| **Status in our docs** | V-web (preprint) |
| **What these notes are based on** | Full arXiv v1 text |

---

## 1. In one paragraph

The authors trained a **conventional 3D nnU-Net** (3d_fullres PlainConvUNet, default plan, no tuning) on the **1,351 labelled BraTS-GoAT 2026 training cases**, which pool **adult glioma, meningioma and brain metastases**, with 5-fold CV and 1,000 epochs per fold. They then evaluated it on the **pooled validation set of 451 cases**, which adds **two populations unseen in training: Sub-Saharan African glioma (SSA) and paediatric tumours (PED)**.

- Under matched fold-0 inference, **mean regional Dice fell from 0.9058 (source out-of-fold) to 0.8310 (pooled validation), a gap of −0.0747**. TC (−0.092) and ET (−0.086) dropped most.
- Ensembling folds, mirroring TTA and a residual encoder gave **no clear improvement**.
- In the labelled out-of-fold cases, **failures concentrated in small and fragmented ET**.

## 2. Data
- **Training (source):** 1,351 labelled cases from GLI, MEN and MET. Per-case cohort labels were **not available**.
- **Validation:** 451 cases from GLI, MEN, MET **plus SSA and PED**. Labels and population mapping hidden. Results come only from the server.
- **Sequences:** T1n, T1c, T2-FLAIR, T2w.
- **Labels:** 1 = NCR/NET, 2 = edema, **3 = ET**. Regions: ET {3}, TC {1, 3}, WT {1, 2, 3}.

## 3. Method
| Item | Detail |
|---|---|
| Framework | nnU-Net v2.6.2, 3d_fullres, **stock plan and trainer, no hyperparameter search** |
| Network | 6-stage PlainConvUNet, patch 128×160×112, batch 2, widths 32 → 320, InstanceNorm + LeakyReLU, **region-based sigmoid outputs (WT, TC, ET)** |
| Training | 1,000 epochs × 250 iterations, Dice + BCE (region-based), deep supervision, **foreground oversampling 0.33**, standard nnU-Net augmentation (geometry, noise, blur, intensity, **simulated low resolution**, gamma, mirroring), SGD with Nesterov momentum 0.99, lr 1e-2 with poly decay. Final (epoch-1000) checkpoint kept. **About 12.3 h per fold on one A100 40 GB.** |
| Inference | 5-fold probability averaging + mirroring TTA over 3 axes; **no connected-component post-processing** |
| Alternative | ResEnc-L (patch 160×192×160, batch 3) |
| Metrics | Server-returned Dice, NSD (tolerance not disclosed) and HD95; paired 10,000-resample bootstrap |

## 4. Results

### Internal (source) out-of-fold
- Per-case OOF Dice: **ET 0.8674, TC 0.9125, WT 0.9267** (strict complete-case mean 0.9034).

### Official pooled validation (450 scored cases)
| Configuration | ET DSC | TC DSC | WT DSC | ET HD95 (mean) |
|---|---|---|---|---|
| Fold 0 | 0.7738 | 0.8246 | 0.8859 | 41.67 |
| **Folds 0–4 + TTA (final)** | **0.7805** | **0.8288** | **0.8854** | 41.18 |
| ResEnc-L, folds 0–4 + TTA | 0.7776 | 0.8249 | 0.8821 | 44.31 |

### Matched fold-0 + TTA: source vs pooled validation (Table 2)
| Region | Source OOF (n = 271) | Pooled validation (n = 450) | Difference [95% interval] |
|---|---|---|---|
| ET | 0.8666 | 0.7811 | −0.0856 [−0.121, −0.049] |
| TC | 0.9174 | 0.8251 | **−0.0923** [−0.122, −0.063] |
| WT | 0.9333 | 0.8869 | −0.0464 [−0.064, −0.029] |
| **Mean** | **0.9058** | **0.8310** | **−0.0747** [−0.098, −0.052] |

### Ablations
- **Mirroring TTA** gave tiny single-fold gains (ET +0.002, WT +0.001). After 5-fold ensembling every change was within ±0.0008. **The 5-fold ensemble gave no clear paired improvement over fold 0.**
- ResEnc-L was slightly lower, with intervals including zero.
- An ET threshold or minimum-component sweep did **not** help.

### Failure analysis (source OOF, labelled)
- Failures = bottom decile of mean regional Dice (threshold 0.7877): 135 of 1,343 cases.
- **Median reference ET volume: 1.04 mL in failures vs 18.66 mL in non-failures** (rank-biserial −0.808). The pattern holds for bottom-5% and bottom-20% definitions.
- After adjusting for ET and WT volume: **more ET components → lower Dice** (ρ = −0.259); **a larger fraction of ET in the dominant component → higher Dice** (ρ = 0.350).
- Example failures: **missed small ET, incomplete fragmented ET, local boundary under-segmentation despite accurate WT.**

## 5. Limitations the authors state
- **The source–validation gap "combines evaluator implementation, case mixture, and possible distributional effects; it is not an estimate of pure population shift."**
- Hidden validation labels and population mapping, so the gap cannot be attributed to SSA or PED specifically.
- Configurations were selected post hoc. The NSD tolerance is undisclosed.
- **The failure analysis is on source populations only** and "may not characterize SSA or PED".

## 6. How our paper uses it
- **Where it is cited:**
  - `draft.md` §II-C: "Kirscher et al. [44] report an nnU-Net trained in-distribution dropping from 0.906 to 0.831 mean regional Dice on the multi-population BraTS-GoAT 2026 validation, with small or fragmented ET the hardest case."
  - `RRD.md` §25 ("generalization gap").
  - `implementation.md` line 313.
  - `medical_research.md` §4.2, §4.3, §5, §6.1 and §6.2.
- **Verified:**
  - ✔ 0.906 → 0.831 (precisely 0.9058 → 0.8310, matched fold-0 + TTA).
  - ✔ Small and fragmented ET is harder.
- **⚠ Wording fixes for `draft.md` §II-C:**
  1. "**trained in-distribution**" is imprecise. The model was trained on source populations (GLI, MEN, MET) and evaluated on a pooled validation set that **adds unseen SSA and paediatric populations**.
  2. The authors stress the gap is **not a pure population-shift estimate**, because evaluator, case mix and distribution are entangled. Include that caveat.
  3. The small/fragmented-ET finding comes from **source out-of-fold failures**, not the validation set.

  Suggested text: "On BraTS-GoAT 2026, a default nnU-Net's mean regional Dice fell from 0.906 on source out-of-fold cases to 0.831 on a pooled validation set that adds unseen Sub-Saharan African and paediatric populations; the authors caution that this gap mixes case mix and distributional effects [44]. In source data, failures concentrated in small, fragmented enhancing tumour."
- **Other useful points:**
  - **Mirroring TTA and fold ensembles give almost no accuracy gain** ([9] found the same). TTA is a *disagreement signal* for us, not an accuracy booster. Say so.
  - **ET volume and fragmentation predict failure** → stratify our ET failure analysis by ET volume, and consider a case-level feature such as "number of predicted ET components" (similar to [33]'s simple features).
  - The ~12 h per fold on an A100 for the default nnU-Net is a useful reference when stating our B1 budget honestly.
