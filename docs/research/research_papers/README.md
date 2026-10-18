# Research paper notes: index

This folder has **one markdown file per paper** cited in `docs/research/` (`medical_research.md` §30, `draft.md`, `RRD.md` §25 and `implementation.md`). There are **54 papers**, and file numbers match our reference numbers `[1]`–`[54]`.

Every note has the same structure:
1. A header table: citation, authors, venue, DOI/links, verification status in our docs, and **what the note is based on** (full text, abstract only, or metadata only).
2. A one-paragraph summary.
3. Problem, data, method and **key results with exact numbers**.
4. Limitations (the authors' own, plus our observations, labelled as such).
5. Key terms.
6. **How our paper uses it**: where it is cited in our docs, what claim it supports, whether our quoted numbers match the paper, and anything to fix or watch.

**Sources:** notes were written from the papers' own text, downloaded in October 2026: arXiv PDFs, open-access journal PDFs, PMC/Europe PMC full text. They were not written from memory. Three exceptions:
- **[49] Kickingereder 2019**: abstract only (Lancet paywall).
- **[36] Alfken 2026**: metadata only (Springer page inaccessible, no preprint). The content is **unread**.
- **[42] BraTS-Africa**: only the arXiv challenge-design paper was read, not the later *Radiology: AI* dataset paper or the *Neuro-Oncology Advances* results paper.

Where only a preprint version was available, the note says so; check the final published version before quoting numbers.

---

## Start here: the papers a reviewer will check first

| Priority | Paper | Why |
|---|---|---|
| 1 | [28] Öchsner 2026, targeted FLAIR dropout | Closest **intervention** prior work. Its own limitation says it does not cover degraded-but-present sequences. |
| 2 | [34] Shet 2026, BraTS-GoAT ensemble reliability | Closest **detection** prior work. Our noise and bias-field levels match theirs. |
| 3 | [33] Zenk 2025, failure-detection benchmark | Source of our detector baseline (pairwise Dice) and metric (AURC) |
| 4 | [27] Ruffle 2023, incomplete imaging data | The absent-sequence reference ("which sequences matter" is already answered) |
| 5 | [10] nnU-Net Revisited | Why we do not propose an architecture; BraTS is "saturated" |
| 6 | [6] nnU-Net and [7] nnU-Net for BraTS | Our recipe's origin, B1/B2 baselines, the empty-ET convention |
| 7 | [42] BraTS-Africa and [43] Amod 2023 | The external cohort: what it is, how many labelled cases, label integers |
| 8 | [51] Ferreira 2024 | HD95 = 374 and lesion-wise metric conventions |
| 9 | [31] Jungo, [32] Mehrtash, [30] QU-BraTS | Uncertainty and calibration background, and the design of our entropy signal |
| 10 | [8] Luu & Park 2022 | Real-world motivation: a BraTS winner failing on artefacts and blur |

---

## All 54 papers

✔ = cited in the `draft.md` body. (list) = in the draft's reference list only. — = not in the draft.

| # | File | Paper (short) | One-line takeaway for us | Draft |
|---|---|---|---|---|
| 1 | [01](01_menze_2015_brats_benchmark.md) | Menze 2015, BRATS benchmark | Founded BraTS and WT/TC/ET; inter-rater Dice 74–85%; fused algorithms beat single ones | (list) |
| 2 | [02](02_bakas_2017_tcga_glioma_labels.md) | Bakas 2017, TCGA labels | Origin of BraTS label definitions; **BraTS images are not bias-corrected** (N4 damaged FLAIR) | — |
| 3 | [03](03_baid_2021_brats2021_benchmark.md) | Baid 2021, BraTS 2021 | Defines our dataset (1,251 training cases); single-annotator labels | ✔ |
| 4 | [04](04_cicek_2016_3d_unet.md) | Çiçek 2016, 3D U-Net | Ancestor of our `UNet3D`; not a brain paper | — |
| 5 | [05](05_kamnitsas_2017_deepmedic.md) | Kamnitsas 2017, DeepMedic | Pre-U-Net 3D CNN; early evidence of a drop on unseen sites | — |
| 6 | [06](06_isensee_2021_nnunet.md) | Isensee 2021, nnU-Net | Our recipe's source; **default augmentation already includes per-modality blur and low-res** | ✔ |
| 7 | [07](07_isensee_2021_nnunet_brats2020.md) | Isensee 2021, nnU-Net BraTS 2020 | Region-based training (B2); empty-ET → HD95 373.13; advises against ET removal in clinic | ✔ |
| 8 | [08](08_luu_park_2022_extending_nnunet.md) | Luu & Park 2022, BraTS 2021 winner | "Minor" gains; **failures from artefacts and blur in one sequence** | ✔ |
| 9 | [09](09_myronenko_2019_autoencoder_regularization.md) | Myronenko 2019, SegResNet + VAE | BraTS 2018 winner; TTA gives only marginal accuracy | — |
| 10 | [10](10_isensee_2024_nnunet_revisited.md) | Isensee 2024, nnU-Net Revisited | CNN U-Nets win; **BraTS 2021 is saturated** (methods within about 1 Dice) | ✔ |
| 11 | [11](11_oktay_2018_attention_unet.md) | Oktay 2018, Attention U-Net | Attention gates (CT pancreas only) | — |
| 12 | [12](12_wang_2021_transbts.md) | Wang 2021, TransBTS | Weak baseline example (3D U-Net ET 70.86) | — |
| 13 | [13](13_hatamizadeh_2022_unetr.md) | Hatamizadeh 2022, UNETR | ViT encoder, 93 M parameters; MSD brain results not comparable with BraTS | — |
| 14 | [14](14_hatamizadeh_2022_swin_unetr.md) | Hatamizadeh 2022, Swin UNETR | ≈ nnU-Net in its own 5-fold CV (B3); nnU-Net folds vary about 3 points on ET | ✔ |
| 15 | [15](15_roy_2023_mednext.md) | Roy 2023, MedNeXt | ConvNeXt U-Net; only +0.3 Dice over nnU-Net on BraTS | — |
| 16 | [16](16_ma_2024_u_mamba.md) | Ma 2024, U-Mamba | Gains vanish without Mamba ([10]); **not tested on BraTS** | — |
| 17 | [17](17_xing_2024_segmamba.md) | Xing 2024, SegMamba | BraTS 2023 numbers, but no nnU-Net baseline | — |
| 18 | [18](18_cox_2024_brainsegfounder.md) | Cox 2024, BrainSegFounder | UK Biobank SSL; +0.35 Dice; T1-only Dice about 0.72 | — |
| 19 | [19](19_ma_2024_medsam.md) | Ma 2024, MedSAM | Box-prompted 2D foundation model; not automatic | — |
| 20 | [20](20_putz_2024_sam_brain_tumor_radiotherapy.md) | Putz 2024, SAM on BraTS | Oracle-prompted TC Dice 0.872/0.919; **SAM's own confidence is unreliable** | — |
| 21 | [21](21_havaei_2016_hemis.md) | Havaei 2016, HeMIS | First missing-modality method; **zero-filling into a standard net collapses** | ✔ |
| 22 | [22](22_ding_2021_rfnet.md) | Ding 2021, RFNet | Region-aware fusion; absent modalities only | ✔ |
| 23 | [23](23_zhang_2022_mmformer.md) | Zhang 2022, mmFormer | Transformer missing-modality model; BraTS 2018 | ✔ |
| 24 | [24](24_liu_2023_m3ae.md) | Liu 2023, M3AE | Masked multimodal SSL; lists "image corruption, artifacts" as causes of missing data | ✔ |
| 25 | [25](25_wang_2023_shaspec.md) | Wang 2023, ShaSpec | Shared/specific features; +3/+5/+3 points | ✔ |
| 26 | [26](26_li_2023_brasyn.md) | Li 2023, BraSyn | Synthesis challenge; **names motion, per-sequence bias fields and anisotropic FLAIR as real problems** | ✔ |
| 27 | [27](27_ruffle_2023_incomplete_imaging_data.md) | Ruffle 2023, incomplete data | **15 separate models (not one)**; WT 0.907–0.945; motion in 7.5% / 29.4% of studies | ✔ |
| 28 | [28](28_ochsner_2026_targeted_flair_dropout.md) | Öchsner 2026, FLAIR dropout | 81.0 → 93.4% without FLAIR; **UPenn = 403 of the 1,251 BraTS 2021 cases** | ✔ |
| 29 | [29](29_ruffle_2025_enhancement_without_contrast.md) | Ruffle 2025, enhancement without contrast | ET predictable without gadolinium; **no test case exceeded entropy 0.5, despite 260 failures** | — |
| 30 | [30](30_mehta_2022_qu_brats.md) | Mehta 2022, QU-BraTS | Voxel-wise uncertainty challenge; segmentation rank ≠ uncertainty rank | ✔ |
| 31 | [31](31_jungo_2020_uncertainty_brain_tumor.md) | Jungo 2020, uncertainty | Subject-level miscalibration; **mean aggregation is near chance for failure detection** | ✔ |
| 32 | [32](32_mehrtash_2020_calibration_segmentation.md) | Mehrtash 2020, calibration | Dice loss → over-confidence; ensembles (M ≥ 5) calibrate | ✔ |
| 33 | [33](33_zenk_2025_failure_detection_benchmark.md) | Zenk 2025, failure detection | **Ensemble pairwise Dice is the best detector; use AURC with continuous risk** | ✔ |
| 34 | [34](34_shet_2026_brats_goat_ensemble_reliability.md) | Shet 2026, GoAT reliability | Single-model confidence flat under corruption; disagreement +23% (bias) / +31% (blur) | ✔ |
| 35 | [35](35_guarino_2026_spatially_aware_uncertainty_aggregation.md) | Guarino 2026, aggregation | Global-average aggregation ranks among the worst; no BraTS | — |
| 36 | [36](36_alfken_2026_silent_failures_rare_tumor_UNVERIFIED.md) | Alfken 2026, silent failures in rare tumours | **UNVERIFIED, content unread.** Authors and venue now known. Do not cite. | — |
| 37 | [37](37_maier_hein_2024_metrics_reloaded.md) | Maier-Hein 2024, Metrics Reloaded | Per-case aggregation; overlap + boundary metric; NSD default; CIs | — |
| 38 | [38](38_reinke_2024_metric_pitfalls.md) | Reinke 2024, metric pitfalls | Empty references, HD outliers, pooled aggregation, implementation drift | — |
| 39 | [39](39_kofler_2023_segmentation_metrics_expert_perception.md) | Kofler 2023, expert perception | Experts preferred CNN outputs to the references; Dice correlates poorly for ET | — |
| 40 | [40](40_pati_2022_federated_learning_glioblastoma.md) | Pati 2022, federated learning | 71 sites; big gains over a weak public model (**check the %s**) | ✔ |
| 41 | [41](41_zenk_2025_fets_challenge.md) | Zenk 2025, FeTS | Good average, institution-specific worst-case failures; blood products confused with ET | ✔ |
| 42 | [42](42_adewole_2023_brats_africa.md) | Adewole 2023, BraTS-Africa | Our external set; lower-quality MRI; **ET = 3** | ✔ |
| 43 | [43](43_amod_2023_generalising_unet_ssa.md) | Amod 2023, U-Net on SSA | **Only 60 labelled SSA cases**; BraTS-only models fail on WT/oedema; fine-tuning helps | ✔ |
| 44 | [44](44_kirscher_2026_nnunet_brats_goat.md) | Kirscher 2026, GoAT nnU-Net | 0.906 → 0.831 (not a pure shift estimate); small and fragmented ET fails | ✔ |
| 45 | [45](45_calabrese_2022_ucsf_pdgm.md) | Calabrese 2022, UCSF-PDGM | Single site; **segmentations made in BraTS 2021**, so it overlaps | ✔ |
| 46 | [46](46_bakas_2022_upenn_gbm.md) | Bakas 2022, UPenn-GBM | BraTS contributing site; overlaps; images not bias-corrected | ✔ |
| 47 | [47](47_van_der_voort_2021_erasmus_glioma_database.md) | van der Voort 2021, EGD | 774 patients, 0.5–3 T, **WT labels only**; data-use agreement | — |
| 48 | [48](48_cepeda_2023_rhuh_gbm.md) | Cepeda 2023, RHUH-GBM | 40 patients, 1.5 T, **real 4–5 mm slices**; ET = 3 | ✔ |
| 49 | [49](49_kickingereder_2019_automated_response_assessment.md) | Kickingereder 2019 | Volumetric ANN response assessment beat RANO as a survival surrogate (abstract only) | ✔ |
| 50 | [50](50_bakas_2024_ai_rano_part2.md) | Bakas 2024, AI-RANO part 2 | Policy: independent validation, reference quality, acquisition variation | ✔ |
| 51 | [51](51_ferreira_2024_brats2023_winner_synthetic_data.md) | Ferreira 2024, BraTS 2023 winner | HD95 = 374 rule; lesion-wise metrics (described only briefly) | ✔ |
| 52 | [52](52_de_verdier_2024_brats2024_post_treatment.md) | de Verdier 2024, BraTS 2024 post-treatment | 98.3% of studies are pre-operative; T1-bright tissue mislabelled as ET | — |
| 53 | [53](53_zhou_2026_bmds_net.md) | Zhou 2026, BMDS-Net | Results on a 15% *validation* split; missing T2 is catastrophic; σ = 0.1 noise had no effect | — |
| 54 | [54](54_wang_2025_smart_test_time_adaptation.md) | Wang 2025, SmaRT | Test-time *adaptation* to SSA/PED; some TTA methods make things worse | — |
| 55 | [55](55_brats_africa_2025_dataset_paper.md) | BraTS-Africa dataset paper, 2025 (added 2026-10-17) | 146 patients (95 gliomas); **all 1.5 T**; CC BY 4.0 on TCIA; author list to verify | ✔ |

---

## Grouped by theme (for writing Related Work)

- **Benchmark and datasets:** [1], [2], [3], [26], [42], [52]; external candidates [43], [45], [46], [47], [48]
- **Recipe and architecture (the "saturated" story):** [4], [5], [6], [7], [8], [9], [10], [11], [12], [13], [14], [15], [16], [17]; foundation models [18], [19], [20]
- **Missing and degraded sequences:** [21], [22], [23], [24], [25], [26], [27], [28], [29]
- **Uncertainty, calibration, failure detection:** [30], [31], [32], [33], [34], [35], ([36])
- **Metrics and evaluation:** [37], [38], [39], [51]
- **Generalisation and external validation:** [40], [41], [42], [43], [44], [54]
- **Clinical context:** [49], [50], [52]

---

## Corrections and checks to make in our documents

These came up while checking our docs against the papers. Each is explained in the linked note.

### `draft.md`
1. **§II-A, [27] Ruffle:** "evaluated a **single** nnU-Net-derived model across all 15 possible sequence subsets" is **wrong**. The paper trained **separate models per subset** (30 models in total). → [27](27_ruffle_2023_incomplete_imaging_data.md)
2. **§II-A, [28] Öchsner:** "independent hospital cohort" is UPenn-GBM, a **held-out BraTS 2021 contributing site**. The full-data 94.8% is the *dropout* model's score; without dropout it was 95.0%. → [28](28_ochsner_2026_targeted_flair_dropout.md)
3. **§II-B, [34] Shet:** "disagreement rose 25–33%". The measured values are **+23% (bias field) and +31% (blur)**. Their disagreement is the **variance of member probabilities**, not pairwise Dice. Also mention that the Dice drop was small (0.900 → 0.882). → [34](34_shet_2026_brats_goat_ensemble_reliability.md)
4. **§II-B, [30] QU-BraTS:** it evaluates **voxel-wise** uncertainty, not case-level. → [30](30_mehta_2022_qu_brats.md)
5. **§II-C, [40] Pati:** the "33% / 23%" are the abstract's figures. The preprint's Results section reports 27 / 33 / 16% (local) and 15 / 27 / 16% (out-of-sample). These are relative to a weak model trained on 231 cases. **Verify against the published version.** → [40](40_pati_2022_federated_learning_glioblastoma.md)
6. **§II-C, [44] Kirscher:** "trained in-distribution" is imprecise. Training used source populations, and validation adds unseen SSA and paediatric cases. The authors say the gap is **not a pure shift estimate**. The small/fragmented-ET finding comes from source out-of-fold cases. → [44](44_kirscher_2026_nnunet_brats_goat.md)
7. **§II-C / §IV-B, BraTS-Africa "lower-field-strength":** confirm in the dataset paper. [42] says "lower-quality MRI"; [54] says "typically below 1.5T". → [42](42_adewole_2023_brats_africa.md) **Resolved 2026-10-17:** the dataset paper [55] reports that all scans were 1.5 T. The draft now says "1.5 T" and cites [55]. → [55](55_brats_africa_2025_dataset_paper.md)
8. **§IV-B, BraTS-Africa size and labels:** 2023 had **60 labelled** cases (15 validation and 20 test labels withheld), and **ET = 3** (BraTS 2021 uses 4). Unit-test the label mapping. → [43](43_amod_2023_generalising_unet_ssa.md)
9. **§III-B:** say that the noise (0.05 / 0.10 / 0.20 × SD) and bias-field (0.3 / 0.5 / 0.8) levels **follow [34]**. Motivate the families with [26] (motion, per-sequence bias field, anisotropic FLAIR), [27] (motion prevalence) and [8] (an artefact and blur failure). → [34](34_shet_2026_brats_goat_ensemble_reliability.md), [26](26_li_2023_brasyn.md)
10. **§III-E, entropy signal ("predicted tumour plus boundary band"):** [31], [33] and [35] show that mean/boundary aggregation is weak and confounded by tumour size. Normalise over the predicted segment ([32]) or mask the boundary ([33]), or pre-register entropy as a weak baseline. → [31](31_jungo_2020_uncertainty_brain_tumor.md)
11. **§III-E / §IV-D:** use **AURC with continuous risk (1 − Dice)** as the primary detection metric ([33] argues against binarising), with binary-failure AUROC at 0.3 / 0.5 / 0.7 as secondary. Note that **3 ensemble members** is below the 5 used and recommended in [32] and [33]. → [33](33_zenk_2025_failure_detection_benchmark.md)
12. **§IV-C:** cite [37] and [38] for the metric choices. Implement lesion-wise metrics from the **official BraTS 2023 definition**; [51] only describes them briefly. Consider adding NSD. → [51](51_ferreira_2024_brats2023_winner_synthetic_data.md), [37](37_maier_hein_2024_metrics_reloaded.md)
13. **[1]** is in the reference list but **not cited in the body**. Cite it or remove it.
14. **Define "TTA" as test-time *augmentation***, because [54] uses TTA for test-time *adaptation*.
15. **Discussion of B1:** nnU-Net's default augmentation already includes per-modality blur and low-resolution simulation ([6]), so B1 is not a "clean" baseline under degradation. → [06](06_isensee_2021_nnunet.md)

### `medical_research.md`
1. **§1:** "absent sequences can be handled by sequence-dropout training [27][28]". [27] used per-subset models, not dropout.
2. **§4.1:** Swin UNETR / nnU-Net 5-fold means. The paper's own Avg row is 0.891 / 0.933 / 0.917 and 0.883 / 0.927 / 0.913. Our recomputed fold means (0.934, 0.918, 0.928) are correct, but say which ones you use. → [14](14_hatamizadeh_2022_swin_unetr.md)
3. **§5, category 6:** U-Mamba [16] did **not** use BraTS.
4. **§6.1 table:**
   - [10] **does** include BraTS 2021 (nnU-Net 91.24).
   - [15] MedNeXt reports BraTS CV 91.57 and test 88.01.
   - [17] "contradicted by [10]": [10] tested U-Mamba, not SegMamba.
   - [18] reports Dice 0.9115.
   - [53] "split unclear": results are on the 15% validation split (n = 188).
5. **§6.2 [34]:** 25–33% should be **+23% / +31%**.
6. **§9:** "nnU-Net: elastic, …". [6]'s defaults have **no elastic deformation**; [7]'s DA variant does. Also, "paired tests, bootstrap, ranking stability [37]" fits [38] better.
7. **§15:** volume error is our inference from [39] + [49] + [50]. [39] does not recommend it directly.
8. **§3.4 / DR-06:** UPenn-GBM is **403 of the 1,251** BraTS 2021 training cases (from [28]).
9. **§30, authors now verified:**
   - [17] Xing, Ye, Yang, Liu, Zhu.
   - [18] Cox, Liu, Stolte, Yang, Liu, See, Ju, Fang.
   - [36] Alfken, Bereska, Hemke, Marquering, Lisowska (AIME 2026, LNCS pp. 136–146).
   - [42] Adewole et al.
   - [50] Bakas, Vollmuth, Galldiks, … Huang (*Lancet Oncol* 25(11):e589–e601).
   - [52] Correia de Verdier, Saluja, … Rudie.
   - [54] Wang, Chen, … Qin, Wang, Tian.

### `RRD.md`
- **A-07 (unverified author lists for [18], [42], [50], [52], [54]):** all resolved. See the individual notes.
- **DR-05 (external set):** expect about 60 labelled BraTS-Africa cases, ET = 3. Consider RHUH-GBM [48] (real thick-slice 1.5 T data with sub-region labels) as the secondary set, and EGD [47] for WT-only checks on low-field data.
- **DR-06 (overlap):** quantified (UPenn = 403 cases; UCSF-PDGM segmentations were produced inside BraTS 2021).
