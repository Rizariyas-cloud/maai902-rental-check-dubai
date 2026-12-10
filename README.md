# Rental Check Dubai
### Cross-Lingual Duplicate Detection and Inconsistency Flagging in UAE Property Listings Using Multilingual Embeddings and Retrieval-Augmented Generation

**MAAI902 Natural Language Processing and LLMs, Task 2: NLP Solution Design**
Risa Fathima (1571783), University of Wollongong in Dubai. Lecturer: Dr Pallavi Ranjan.

![Pipeline](figures/fig_pipeline.png)

## What this project does
Renters in Dubai often see the same flat posted more than once, sometimes in English and Arabic, or a listing whose text disagrees with its own details. This prototype flags such listings so a person can **verify** them. It never says "fraud".

1. **Duplicate detection across English and Arabic**: TF-IDF baseline versus two multilingual embedding models, LaBSE and Multilingual-E5.
2. **Hybrid check**: a text match only counts if bedrooms are equal and price and size are within 10%.
3. **Inconsistency flags**: rules compare bedrooms and furnishing in the text with the listing's fields.
4. **Tenancy-rules assistant (RAG)**: retrieves and quotes official Dubai sources word for word, or declines.

## Research questions
- **RQ1.** How effectively can multilingual embeddings detect potential duplicate UAE property listings across English and Arabic?
- **RQ2.** Which embedding model performs better?
- **RQ3.** Can structured listing details reduce false positives?

## Key results, course version (test set: 200 properties, 1,110 pairs)
| Model | All pairs F1 | English-Arabic F1 (95% CI) | English-Arabic AUROC | English-English F1 |
|---|---|---|---|---|
| TF-IDF | 0.771 | 0.510 | 0.657 | 0.990 |
| LaBSE | 0.797 | 0.701 (0.657-0.738) | 0.821 | 0.893 |
| Multilingual-E5 | 0.797 | 0.716 (0.678-0.751) | 0.850 | 0.883 |

- **RQ1:** embeddings clearly beat word overlap across languages (F1 about 0.71 vs 0.51).
- **RQ2:** LaBSE and E5 tie on F1 (intervals overlap); E5 ranks pairs best (AUROC 0.850) and was chosen.
- **RQ3:** yes. Adding bedrooms, price and size cut E5's false alarms on similar flats from **97 to 42**, raised precision from **0.740 to 0.885** (F1 0.797 to 0.873), and cleared 147 of 208 real identical-text template pairs.
- Contradiction rules: furnishing flags were right 7 of 8 times, bedroom flags 3 of 12 (manual check of 20 real flags).
- Rules assistant: right page in the top 3 for 7 of 14 answerable questions; refused 4 of 5 out-of-scope questions.

![F1 results](figures/fig_f1.png)

## Data (course version)
- 600 Dubai rental apartment listings collected from Bayut with the Apify Bayut scraper, cleaned to 541 anonymised listings.
- None of the descriptions were in Arabic, so the opening sentences of 300 sampled properties were machine-translated to Arabic with NLLB-200 (distilled 600M) to build a controlled English-Arabic test set.
- **The scraped data is not included in this repository** (privacy and Bayut's terms of use). Agent and agency names, phone numbers and links were removed during cleaning, and agencies were replaced by anonymous poster IDs.

## Repository contents
| Path | What it is |
|---|---|
| `notebooks/MAAI902_Notebook1_Data_Collection_and_Cleaning.ipynb` | Course version: data collection (Apify) and cleaning |
| `notebooks/MAAI902_Notebook2_Models_RAG_Demo_FINAL.ipynb` | Course version (Kaggle, T4 GPU): models, evaluation, RAG and demo |
| `notebooks/MAAI902_ALL_IN_ONE_2000_KAGGLE.ipynb` | Larger run used for the research paper: more listings, cleaning, models, RAG and demo in one notebook |
| `notebooks/MAAI902_Paper_Extra_Experiments_KAGGLE.ipynb` | Extra experiments for the paper (see below) |
| `app/demo_app.py` | Starts the demo website from the saved output zips, on Kaggle or a laptop (latest demo version) |
| `results/paper_extra_experiments/` | Summary results of the extra experiments (no listing text or IDs) |
| `figures/` | Figures used in the course report |
| `requirements.txt` | Python packages |

## Research paper version (1,363 listings)
The project was extended into a conference paper, *Cross-Lingual Matching of Dubai Rental Listings Using Multilingual Embeddings and Structured-Field Verification*. The paper uses a larger collection (1,470 records, cleaned to 1,363 listings) and a benchmark of 600 sampled listings, evaluated over three random seeds (42, 1, 2). The results above are from the smaller course version and differ from the paper.

Main findings of the paper (test set, mean over three seeds):
- **Text-only matching:** Multilingual-E5 had the highest English-Arabic F1 (0.717), ahead of LaBSE (0.677) and TF-IDF (0.493, fitted on validation texts only).
- **Fields as a yes/no rule:** bedrooms, rent and size alone reached English-Arabic F1 0.898; adding text with re-selected thresholds gave 0.892-0.900, so text did not improve pair classification on this benchmark.
- **Ranking:** among about 38 field-compatible listings, text similarity put the source listing first for 74.5% (Multilingual-E5) and 80.3% (TF-IDF) of Arabic queries, against 8.8% for random order.
- **Rent changes:** ranking by closest rent and size works only when values are copied exactly; with a 10% rent change its Recall@5 fell to 0.25, while fields + Multilingual-E5 kept 0.91.
- **Rewording test:** on back-translated English, TF-IDF (F1 0.879) beat the embedding models, so this test showed no embedding advantage for English rewording.

`MAAI902_Paper_Extra_Experiments_KAGGLE.ipynb` reproduces these extra analyses. It reuses `maai902_part1_outputs.zip` and `maai902_part2_outputs.zip` from the larger run (attach them with *Add Input*, set *GPU T4* and *Internet: On*, then *Run All*). Its first check confirms the saved results are reproduced exactly (largest F1 difference 0.000). All Arabic text in the benchmark is machine-translated and all positive pairs are synthetic, so these numbers are not deployment accuracy.

## How to run
**Notebooks (Kaggle):** upload the notebook, set *Accelerator: GPU T4* and *Internet: On*, add your Apify token as a Kaggle secret named `APIFY_TOKEN` (never paste it into the code), attach your own data with *Add Input*, then *Run All*.

**Demo on a laptop:**
```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 app/demo_app.py /path/to/folder
```
The folder must contain `maai902_part1_outputs.zip`, `maai902_part2_outputs.zip` (created by the notebooks) and the official `.txt` rule pages. The website opens at http://127.0.0.1:7860.

![Demo](figures/demo_find_a_home.png)

## Models
| Model | Full name | Size |
|---|---|---|
| TF-IDF | Term Frequency-Inverse Document Frequency | no training |
| LaBSE | Language-agnostic BERT Sentence Embedding | about 0.5B parameters, 768-d |
| Multilingual-E5 (base) | EmbEddings from bidirEctional Encoder rEpresentations | 278M parameters, 768-d |
| NLLB-200 distilled 600M | No Language Left Behind | 600M parameters (test texts only) |

## Ethics
Flags say "please verify" and show the evidence; the prototype never removes or labels a listing. Personal data is removed before analysis, and the raw data stays private. Rule answers are quoted from official sources and are not legal advice. Limitations: synthetic positives and machine-translated Arabic, one portal and one snapshot, uneven coverage of areas and agencies.

## Main references
Feng et al. (2022) LaBSE · Wang et al. (2024) Multilingual E5 · NLLB Team (2022) · Reimers and Gurevych (2019) Sentence-BERT · Lewis et al. (2020) RAG · Salton and Buckley (1988) TF-IDF. Full list in the report.
