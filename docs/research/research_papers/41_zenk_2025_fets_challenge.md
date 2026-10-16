# Towards fair decentralized benchmarking of healthcare AI algorithms with the Federated Tumor Segmentation (FeTS) challenge

| | |
|---|---|
| **Our reference no.** | [41] |
| **Authors** | Maximilian Zenk, Ujjwal Baid, Sarthak Pati, … Klaus Maier-Hein, Spyridon Bakas, and the FeTS consortium (large author list) |
| **Venue** | *Nature Communications*, vol. 16, 6274, 2025 (received 29 Jun 2024, accepted 20 May 2025) |
| **DOI / link** | [10.1038/s41467-025-60466-1](https://doi.org/10.1038/s41467-025-60466-1) · [PMC12238412](https://pmc.ncbi.nlm.nih.gov/articles/PMC12238412) |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full open-access text (Europe PMC full-text XML) |

---

## 1. In one paragraph

FeTS (the Federated Tumor Segmentation challenge, 2021–2022) benchmarked two things:

- **Task 1:** **federated-learning aggregation methods** in realistic FL simulations with data from 23 sites.
- **Task 2:** **state-of-the-art brain-tumour segmentation models evaluated "in the wild"**. **41 centrally trained models**, including BraTS 2021 entries, were sent to **32 institutions on 6 continents** and evaluated there on local data that never left the site.

Task 1 found that **adaptive aggregation and selective client sampling** improve both performance and efficiency. Task 2 found **good generalisation on average** (median DSC mostly above 0.9) **but data-specific failure modes in the worst case**. Some institutions, and individual cases even at sites seen in training, showed clear drops, mostly for **TC and ET**.

## 2. Task 2 design (most relevant)
- **Training data:** centralised multi-institutional glioma data (FeTS 2022, BraTS-style, **with institution partition labels available**).
- **Test data:** distributed test hubs at 32 institutions. Models were circulated in containers and run locally, so data stayed at each site.
- **Models:** 41, including the 5 original FeTS 2022 Task 2 submissions **and the BraTS 2021 models**.
- **Metrics:** DSC (and HD95) for ET, TC and WT, compared with an **inter-rater DSC of about 0.83** averaged over regions.

## 3. Results
1. **Performance varies much more between institutions than between top models.** In the heat map, the top models are close within each institution row, and the rows differ a lot.
2. **Reduced performance at several sites** (e.g., institution IDs 11, 16, 10, 30), mostly for TC and ET.
3. **Failures occur at sites seen *and* unseen in training.** It is not only a matter of new sites. Some cases fail even at familiar ones.
4. **Common failure modes** (qualitative review of the top model's errors):
   - **WT:** hyperintensities from **other pathologies labelled as edema**.
   - **ET:** **small contrast enhancements disconnected from the main lesion are missed**; regions bright on *both* T1 and T1-Gd (e.g., **blood products**) are labelled ET.
   - **TC:** unclear necrotic/cystic parts; NCR segmented at random near ET.
   - **Reference label errors** also exist in the data.
5. **BraTS 2021 models kept their state-of-the-art status.** The best FeTS 2022 submissions ranked only 7th–9th once BraTS 2021 models were included. **Only one submission explicitly targeted dataset shift** (test-time BatchNorm statistic adaptation).
6. **Label-QC finding:** sorting test cases by Dice between the BraTS 2021 winner's prediction and the reference put **54.4% of the cases with major annotation errors among the lowest-scoring 20%**. Model–reference disagreement can help find label errors.

## 4. Authors' conclusions and limitations
- "Existing BraTS models generalized well to unseen sites (in terms of median performance)", **but** "individual test cases exhibited failures that were visually confirmed as not related to inter-rater differences", so robustness and reliability "could be further improved". Models "may not be robust enough for widespread deployment without institution-specific adaptation."
- Multi-site evaluation is costly to coordinate. Quality-control tools are needed. **Scarce test metadata** limited the failure analysis.
- Few participants addressed distribution shift methodologically.

## 5. How our paper uses it
- **Where it is cited:**
  - `draft.md` §II-C: "The Federated Tumor Segmentation (FeTS) benchmark [41] found good average cross-institution generalization but institution-specific worst-case failures."
  - `RRD.md` §25 ("generalization gap; worst-case reporting").
  - `medical_research.md` §4.2, §5, §6.1 and §6.2 ("Supports reporting worst-case and per-site results, not just means").
- **Verified:** ✔ 32 institutions. ✔ "Good generalization on average, albeit the worst-case performance revealed data-specific modes of failure" is the abstract's wording.
- **Arguments it supports:**
  1. **Report worst-case results** (worst-decile Dice, fraction of cases with Dice < 0.5) and **not only means**. This is exactly our protocol.
  2. **Failures happen even at seen sites.** In-distribution failure detection (our locked test set) is meaningful, not just external.
  3. **Failure modes overlap with our degradation logic:** missed small, disconnected ET connects to ET degradation and lesion-wise metrics; T1-bright blood products being labelled ET is the kind of error a **T1 ↔ T1ce swap** would provoke. **This is a good citation to motivate the swap condition.**
  4. Few methods target distribution shift directly, which motivates our M2/M3 interventions.
