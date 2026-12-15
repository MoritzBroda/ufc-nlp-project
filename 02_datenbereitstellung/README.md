# 02 Data provision

This phase builds the analysis table: one row per fighter with interview text, odds, result and round statistics.

## Pipeline

| # | File | Purpose |
|---|---|---|
| 1 | `data_prep.ipynb` | Joins UFCStats and betting odds by date and fighter names. Swapped corners are handled, and the odds follow the name. |
| 2 | `video_suche.py` | Searches the three YouTube channels for media-day videos of both fighters, uploaded before the fight. |
| 3 | `annotation/video-check/` | Browser tool used to confirm every match of video and fighter by hand. Interviews through an interpreter are excluded. |
| 4 | `sprechertrennung/transkribieren.py` | Transcribes the confirmed interviews with WhisperX and separates speakers with pyannote. The speaker with the most speaking time is the fighter. |
| 5 | `sprechertrennung/pruefliste.py`, `korrektur.py` | Lists conspicuous transcripts for checking and applies the corrections. |
| 6 | `analysetabelle.ipynb` | Builds the final tables, checks that every video was uploaded before the fight, and draws the exploratory figures in `grafiken/`. |

Scripts in `sprechertrennung/` are started from that folder and notebooks from `02_datenbereitstellung/`. Audio files are not included.

## Sample

| Filter step | Fights | Fighters |
|---|---|---|
| Fights with pre-fight odds | 6,935 | 13,870 |
| Video found for both fighters | 514 | 1,028 |
| Both corners confirmed by hand | 277 | 554 |
| Transcribed and checked | 276 | 552 |
| With a winner (analysis sample) | 275 | 550 |

We checked 76 transcripts by hand: 56 flagged cases and a random sample of 20. Of these, 14 were corrected.

## Quality of the speaker separation

Ten videos (90 minutes) were labelled by hand with `annotation/label-tool/`, six of them by both authors. Agreement is measured in steps of 0.1 seconds.

| Comparison | Agreement | Cohen's κ |
|---|---|---|
| Human vs. human (6 videos) | 94.6 % | 0.92 |
| WhisperX with pyannote vs. human (10 videos) | 91.2 % | 0.87 |
| pyannote alone vs. human (10 videos) | 88.8 % | 0.84 |

Only 1.4 % of the time assigned to fighters belongs to a reporter. The comparisons are in `sprechertrennung/uebereinstimmung.ipynb` and `sprechertrennung/whisper_test.py`.

## Main data files

| File | Content |
|---|---|
| `data/analyse/analysetabelle.csv` | One row per fighter: full interview, first answer, odds without bookmaker margin (`p_quote`), result (`sieg`) and control variables. `wertbar` marks fights with a winner. |
| `data/analyse/runden_lang.csv` | One row per fighter and round, including the strike difference per minute |
| `data/analyse/filter.csv` | The filter steps shown above |
| `data/audio/transkripte_final.json` | Final transcripts with speaker roles and time stamps |
| `data/youtube/video_zuordnung.csv` | Video assigned to each fighter and fight |
| `data/kaggle/` | Raw tables used from the two Kaggle datasets |

The **first answer** is the answer to the first reporter question of at least four words. The literal question "How are you feeling?" or a close variant opens only 63 of the 552 interviews (column `standardfrage`).
