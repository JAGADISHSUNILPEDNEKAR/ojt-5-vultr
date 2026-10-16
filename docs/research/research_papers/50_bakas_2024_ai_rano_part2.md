# Artificial Intelligence for Response Assessment in Neuro Oncology (AI-RANO), part 2: recommendations for standardisation, validation, and good clinical practice

| | |
|---|---|
| **Our reference no.** | [50] |
| **Authors** | Spyridon Bakas, Philipp Vollmuth, Norbert Galldiks, Thomas C. Booth, Hugo J. W. L. Aerts, Wenya Linda Bi, Benedikt Wiestler, Pallavi Tiwari, Sarthak Pati, Ujjwal Baid, Evan Calabrese, Philipp Lohmann, Martha Nowosielski, Rajan Jain, Rivka Colen, Marwa Ismail, Ghulam Rasool, Janine M. Lupo, Hamed Akbari, Joerg C. Tonn, David Macdonald, Michael Vogelbaum, Susan M. Chang, Christos Davatzikos, Javier E. Villanueva-Meyer, Raymond Y. Huang, and the RANO group. Our §30 says "authors not verified (the page returned 403)". **They are confirmed here from PubMed and the PMC author manuscript.** |
| **Venue** | *The Lancet Oncology*, vol. 25, no. 11, pp. e589–e601, November 2024 (Policy Review) |
| **DOI / link** | [10.1016/S1470-2045(24)00315-2](https://doi.org/10.1016/S1470-2045(24)00315-2) · [PubMed 39481415](https://pubmed.ncbi.nlm.nih.gov/39481415/) · author manuscript [PMC12007431](https://pmc.ncbi.nlm.nih.gov/articles/PMC12007431/) |
| **Status in our docs** | Title and venue V-web; authors unverified (**now verified**) |
| **What these notes are based on** | Full text of the PMC author manuscript |

---

## 1. In one paragraph

This is a **Policy Review from the RANO group's AI working group (AI-RANO)**. It sets out recommendations for **standardisation, validation and good clinical practice** of AI (including radiomics and deep learning) in neuro-oncology response assessment. Its theme is that clinical translation is held back by problems with **generalisability, reproducibility, scalability and validation**. It reviews what affects the **repeatability, reproducibility and stability** of AI models, points to public data and open-source tools, and describes a path to "trustworthy AI enabling the next generation of clinical trials."

## 2. Factors affecting reproducibility and stability (main sections)
1. **Patient population selection:** use large, diverse, multi-institutional cohorts. Demographics, tumour genetics, treatments and imaging timing vary between institutions and regions (e.g., **more advanced presentation in under-served regions**).
2. **Reference standard:** manual segmentations "**cannot always be considered the gold standard**". Inter- and intra-rater variability (especially for infiltrative tumours) should be measured and reduced with protocols, consensus or adjudication.
3. **Image acquisition:** scanner, field strength and sequence parameters change image features and radiomics.
4. **Pre-processing, harmonisation, domain adaptation:**
   - The **BraTS standardised pipeline** (registration to **SRI24**, skull stripping, intensity normalisation) is widely used. **SRI24 gave more consistent results across scanners** than other atlases.
   - Harmonisation is either post hoc (statistical, e.g., ComBat-style) or generative (GAN-based removal of scanner effects); the latter needs more validation.
   - **"Even if a model is built upon well-harmonised and very diverse data, new imaging protocols might emerge that have not been seen in former training datasets."** Adaptation methods are being pursued.
5. **Delineation of tumour boundaries:** automated segmentations depend on **image quality**, label quality, initialisation and evaluation metrics. Post-processing can improve repeatability.
6. **Feature extraction parameterisation:** follow the Image Biomarker Standardisation Initiative (IBSI) for radiomics.

## 3. Panel: limitations and recommendations
| Limitation | Recommendation |
|---|---|
| Heterogeneous populations and subtypes | Annotate demographics, genetics and treatment in detail |
| Small samples for specific subtypes | Large public databases or federated learning |
| **Questionable reliability of the reference standard** | **Ensure reference quality, including its definition and an evaluation of variability** |
| **Variations in image acquisition** | **Standardised protocols, harmonisation, large and diverse datasets** |
| Variations in feature extraction | Report algorithms with standardised definitions |
| **Paucity of independent validation** | **Validate on independent cohorts through multi-institutional collaboration** |

## 4. Tools and outlook
- Lists free research tools (3D Slicer, BraTS Toolkit, CaPTk, FeTS tool, GaNDLF, HD-GLIO, MITK, PyRadiomics and others), **none validated for clinical use**.
- Examples of clinical translation: HD-GLIO-AUTO volumetric response assessment integrated into XNAT (which builds on [49]), and CaPTk in a radiotherapy dose-escalation trial.
- **Conclusion:** clinical use of AI remains elusive, mainly because of insufficient validation with large samples and rigorous multicentre trials. The authors recommend standardised open-source tools and reporting, and federated collaborations.

## 5. How our paper uses it
- **Where it is cited:**
  - `draft.md` §I (first sentence, with [49]).
  - `medical_research.md` §5 (category 14), §7 Gap B (ET drives response assessment), §9, and **§26 Claims** ("'Clinically validated' requires a prospective or clinical-reader study, clinical endpoint, regulatory-grade protocol [50] — Not supported. Never claim this").
- **Update for our docs:** the **authors are now verified** (Bakas S., Vollmuth P., Galldiks N., … Huang R. Y.; RANO group), and the volume, issue and pages are **25(11):e589–e601**. Fill these into `medical_research.md` §30 and the `RRD.md` A-07 open question.
- **Arguments it supports:**
  1. **Independent validation is a recognised gap** ("paucity of AI models with independent validation"), so our external BraTS-Africa evaluation follows an AI-RANO recommendation.
  2. **Acquisition variation is a known threat**, and new protocols will appear that were not in training. This supports a reliability or failure-detection layer rather than relying on harmonisation alone.
  3. **Reference standards are imperfect**, together with [39] and [3].
  4. **Claims discipline:** our paper must not claim clinical validation. This Policy Review describes what clinical validation would require.
