# "How are you feeling?" and UFC Fight Outcomes

**Does media-day language predict performance beyond the betting odds?**

Jonas Schrepfer and Moritz Broda · Natural Language Processing (W4DSKI_301.1) · DHBW Ravensburg

This repository contains the code, data, human labels and results of the seminar paper. We transcribed the media-day interviews of both fighters in 275 UFC fights (550 fighters, 2016–2026), joined them with round statistics and betting odds, and tested whether what fighters say before a fight adds anything to what the odds already predict.

**Result: it does not.** None of our confirmatory hypotheses is supported, and no text method improves on a model that only knows the odds.

## Research question

> How does what UFC fighters say in fight-week media day interviews relate to their performance in the fight, beyond what the pre-fight betting odds already predict? And how does this relationship change over time, round by round within the fight? We start with the opening question "How are you feeling?" and compare it with the full interview.

The eight hypotheses and the success criterion are listed in [01_projektauftrag](01_projektauftrag/README.md).

## Approach

The project follows the phases of the DASC-PM process model.

1. **Data.** Interviews were transcribed with WhisperX and split into reporter and fighter with pyannote. They were then joined with UFCStats results and pre-fight odds.
2. **Paired design.** Each fight is one observation: the features of fighter A minus those of fighter B, with the odds always in the model.
3. **Five stages on the same task and the same folds**, each for the first answer and for the full interview: odds only, word lists (with VADER and NRC), TF-IDF, embeddings (`nomic-embed-text`) and a zero-shot LLM rating (`qwen3.5:9b`, run locally).
4. **Validity.** Agreement with human labels, permutation test, bootstrap intervals, Benjamini–Hochberg correction and a manual error analysis.

## Results

Ten times repeated 5-fold cross-validation on the full interviews. Lower log-loss is better.

| Stage | Method | Log-loss | AUC | Δ log-loss vs. odds [95 % CI] |
|---|---|---|---|---|
| 0 | Odds only | 0.5998 | 0.729 | – |
| 1 | Word lists, VADER, NRC | 0.5994 | 0.733 | −0.0009 [−0.0105, 0.0092] |
| 2 | TF-IDF | 0.6027 | 0.728 | 0.0022 [−0.0011, 0.0058] |
| 3 | Embeddings | 0.6064 | 0.728 | 0.0037 [−0.0181, 0.0257] |
| 4 | Zero-shot LLM | 0.6021 | 0.726 | 0.0023 [−0.0001, 0.0046] |

Δ is computed on the predictions averaged over the ten repetitions, so it can differ slightly from the difference between the log-loss values.

- The betting favourite wins 67.3 % of the fights.
- The smallest corrected value among the seven confirmatory tests (H1–H4) is q = 0.61.
- In the permutation test, the real features do no better than shuffled ones (p = 0.15 to 0.63).
- The LLM agrees only moderately with human confidence ratings (κ = 0.31, compared with κ = 0.55 between the two humans).

## Repository structure

| Folder | Content |
|---|---|
| [01_projektauftrag](01_projektauftrag/README.md) | Project mandate: hypotheses and success criterion |
| [02_datenbereitstellung](02_datenbereitstellung/README.md) | Data provision: video search, transcription, speaker separation, join, data files |
| [03_analyse](03_analyse/README.md) | Analysis and evaluation: scripts `01`–`08`, human labels, all result files |
| [04_nutzbarmachung](04_nutzbarmachung/README.md) | Deployment: tables and figures of the paper, web app for browsing the results |
| [05_nutzung](05_nutzung/README.md) | Use: implications, limitations, next steps |

Folder names, code comments and column names are in German.

## Reproducing the results

Python 3.11–3.13, from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The analysis table and the outputs of the LLM and the embedding model are included, so the analysis runs without a GPU and without downloading any videos:

```bash
python 03_analyse/01_merkmale.py
python 03_analyse/02_effekte.py
python 03_analyse/03_runden.py
python 03_analyse/06_fightin_words.py
python 03_analyse/07_methodenvergleich.py
python 03_analyse/08_validitaet.py
python 04_nutzbarmachung/paper/erzeuge_tabellen_abbildungen.py
```

Scripts `04` (LLM) and `05` (embeddings) need [Ollama](https://ollama.com) with the models `qwen3.5:9b` and `nomic-embed-text`. Transcribing the videos again needs `requirements-audio.txt`, ffmpeg and an NVIDIA GPU.

## Data sources

| Source | Content | Licence |
|---|---|---|
| [UFC DATASETS 1994-2026](https://www.kaggle.com/datasets/neelagiriaditya/ufc-datasets-1994-2025) (Aditya Ratan, Kaggle) | Events, fights and round statistics from UFCStats | CC0 |
| [Ultimate UFC Dataset](https://www.kaggle.com/datasets/mdabbert/ultimate-ufc-dataset) (mdabbert, Kaggle) | Pre-fight betting odds | CC BY 4.0 |
| YouTube channels MMA Junkie, UFC and MMA Fighting | Media-day interviews, transcribed by us | Rights remain with the channels |

## Authors

- Jonas Schrepfer ([@Kingofstrix](https://github.com/Kingofstrix))
- Moritz Broda ([@MoritzBroda](https://github.com/MoritzBroda))
