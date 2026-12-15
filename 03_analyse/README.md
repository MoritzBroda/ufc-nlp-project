# 03 Analysis

This phase measures language features, tests the hypotheses, compares the methods and checks the validity of the results. All scripts run from the repository root and write to `ergebnisse/`.

| Script | Purpose |
|---|---|
| `01_merkmale.py` | Stage 1 features: word lists, VADER and NRC per 100 words |
| `02_effekte.py` | Stage 0 and effects on winning at equal odds (H1, H2, H5–H7) |
| `03_runden.py` | Effects per round and trend over rounds 1–3 (H4), with robustness checks |
| `04_llm.py` | Stage 4: zero-shot LLM rating of confidence and mood |
| `05_embeddings.py` | Stage 3: text embeddings |
| `06_fightin_words.py` | Words typical of winners and losers (log-odds ratio with Dirichlet prior) |
| `07_methodenvergleich.py` | Cross-validated comparison of stages 0–4 (H3, H8) and the final Benjamini–Hochberg correction |
| `08_validitaet.py` | Permutation test, error analysis, checks of the LLM and the word lists |

`gemeinsam.py` holds the paired design and the cross-validation. Run `07` after `03`, because `07` adds H3 to the correction.

## Findings

- **Hypotheses:** None of the confirmatory tests is significant after correction (smallest q = 0.61, for hedges in the first answer).
- **Method comparison:** No stage has a significantly lower log-loss than the odds. TF-IDF on the first answer is significantly worse.
- **Rounds:** The effect of certainty or hedging shows no significant trend over rounds 1–3. This also holds for the raw strike difference and without stoppage rounds.
- **Nominal results:** Some exploratory, uncorrected tests fall below p = 0.05. For the strike difference over the whole fight, these are hedges in the full interview (p = 0.010) and two features of the first answer. For the trend over rounds, opponent focus in the full interview is below 0.05 in both robustness checks (p = 0.021 and p = 0.003) but not in the main analysis (p = 0.162). Given the number of tests, we do not treat these as evidence.

## Human labels

The tools and labels are in `labeln/`. Start the tools with `python 03_analyse/labeln/server.py`.

| Task | Size | Result |
|---|---|---|
| Confidence of the first answer, both authors | 50 answers | Human vs. human κ = 0.55, LLM vs. each author κ = 0.31 |
| Do the most frequent expressions really signal certainty or hedging? Both authors | 200 passages | 56 % agreement, κ = 0.21 |
| Are word-list hits correct? One author | 140 hits | 80–100 % correct, depending on the list |
| Main reason for a wrong prediction, one author | 50 fights | See below |

**Word lists.** After a first run, the 20 most frequent expressions were rated without showing odds or results. An expression stays if at least half of all ratings confirm it. Seven were removed: *obviously* from certainty; *a little bit*, *I believe*, *I don't know*, *kind of*, *try* and *I feel like* from hedges. The confirmatory results were null before and after this revision.

**Error analysis.** In the 50 fights where language hurt the prediction most, the main reasons were short or empty answers (34 %), transcript or speaker errors (20 %), surprises in the fight (20 %), trash talk (18 %) and stock phrases (8 %).

**LLM.** All 1,200 calls returned valid output. In 50 answers rated three times, 96 % received the same label each time.
