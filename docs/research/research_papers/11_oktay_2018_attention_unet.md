# Attention U-Net: Learning Where to Look for the Pancreas

| | |
|---|---|
| **Our reference no.** | [11] |
| **Authors** | Ozan Oktay, Jo Schlemper, Loic Le Folgoc, Matthew Lee, Mattias Heinrich, Kazunari Misawa, Kensaku Mori, Steven McDonagh, Nils Y. Hammerla, Bernhard Kainz, Ben Glocker, Daniel Rueckert (Imperial College London and others) |
| **Venue** | MIDL 2018 (Medical Imaging with Deep Learning) |
| **Link** | [arXiv:1804.03999](https://arxiv.org/abs/1804.03999) · code: [github.com/ozan-oktay/Attention-Gated-Networks](https://github.com/ozan-oktay/Attention-Gated-Networks) |
| **Status in our docs** | V-known. **Not a brain-tumour paper; cited only for the attention mechanism.** |
| **What these notes are based on** | Full arXiv v3 text |

---

## 1. In one paragraph

The paper adds **attention gates (AGs)** to the skip connections of a 3D U-Net. Each gate uses a coarser-scale "gating signal" to compute per-voxel attention coefficients α ∈ [0, 1]. These down-weight irrelevant background features before they are concatenated into the decoder. The goal is to drop the separate organ-localisation network used in cascaded pipelines. On abdominal CT (pancreas, spleen, kidney), AGs improved pancreas Dice by about 2–3 points at a small cost in parameters and runtime. **No brain MRI experiments.**

## 2. Method
- **Additive soft attention.** For skip feature x and gating signal g (from the coarser decoder level): q = ψᵀ(ReLU(W_xᵀx + W_gᵀg + b_g)) + b_ψ, then α = sigmoid(q). The output is x · α.
- Grid-based gating, so attention is local and not a global vector. Multi-dimensional coefficients are possible for multi-class tasks.
- Gates are initialised to pass everything through. Training is end-to-end with no extra supervision.
- Training details: Adam, batch normalisation, deep supervision, Dice loss, affine/flip/crop augmentation, CT resampled to 2 mm isotropic.

## 3. Data
- **CT-150:** 150 abdominal CT scans of gastric-cancer patients (pancreas, liver, spleen labels). Splits 120/30 and 30/120.
- **TCIA Pancreas CT-82:** 82 contrast-enhanced CT scans, split 61 train / 21 test.

## 4. Results
| Dataset / split | U-Net pancreas DSC | Attention U-Net pancreas DSC |
|---|---|---|
| CT-150, 120 train / 30 test | 0.814 ± 0.116 | **0.840 ± 0.087** |
| CT-150, 30 train / 120 test | 0.741 ± 0.137 | **0.767 ± 0.132** |
| CT-82, from scratch | 0.815 ± 0.068 | 0.821 ± 0.057 |
| CT-82, fine-tuned | 0.820 ± 0.043 | 0.831 ± 0.038 |

- Parameters 5.88 M → 6.40 M; inference time 0.167 s → 0.179 s (input 160×160×96).
- Wider U-Nets with more parameters (6.44 M and 10.40 M) reached only 0.821 and 0.825, so the gain is **not just from added capacity**.
- AGs mainly increase **recall** (pancreas recall 0.806 → 0.841, p = .005).
- No gain on high-contrast organs (kidney 0.963 → 0.964).

## 5. Limitations
- CT only, small test sets, gains of a few points with large SDs.
- No comparison against a self-configuring baseline. Later work ([10]) shows such architecture gains often vanish against a well-tuned nnU-Net.

## 6. How our paper uses it
- **Where it is cited:** `medical_research.md` §5 (category 3, attention-based) and §11 ("Add attention gates — No", grouping [11] with axial attention [8], where gains were "minor").
- **Not cited in `draft.md` or `RRD.md`.**
- **Purpose:** only to name the attention-gate mechanism when arguing that **adding attention is not research** for this project.
- **Caution:** do **not** cite it as BraTS evidence. On BraTS, the closest evidence is [8], where axial attention in the decoder did not help (CV average 90.77 against the 91.40 baseline).
