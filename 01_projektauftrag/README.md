# 01 Project mandate

This phase defines the question, the hypotheses and how success is measured.

## Hypotheses

All effects are meant at equal betting odds, so they describe what language adds to the odds.

| | Hypothesis | Measure |
|---|---|---|
| **Confirmatory** | | |
| H1 | Fighters who speak with certainty do better than the odds expect. | Certainty word list |
| H2 | Fighters who hedge a lot do worse than the odds expect. | Hedge word list |
| H3 | The first answer carries more signal than the full interview. | Difference in log-loss, stage 1 |
| H4 | The relationship is strongest in round 1 and weakens over the fight. | Trend of the effect over rounds 1–3 |
| **Exploratory** | | |
| H5 | Fighters who talk more about the opponent than about themselves do worse. | Share of opponent references |
| H6 | Confidence helps underdogs most. | Interaction of certainty and odds |
| H7 | Fear goes with weaker performance, joy with better performance. | NRC emotion lexicon, VADER |
| H8 | An LLM rating of confidence explains more than word lists. | Difference in log-loss, stage 4 vs. stage 1 |

## Target variables

- **Main:** win or loss.
- **Second (H4):** difference in significant strikes per minute in each round. Every round counts as at least one minute, so very short rounds do not produce extreme rates.

## Success criterion

- **Effect:** regression with the odds as control. The confirmatory tests are corrected together with Benjamini–Hochberg, and an effect counts if q < 0.05.
- **Prediction:** repeated cross-validation. Language helps if odds plus language has a lower log-loss than the odds alone and the 95 % bootstrap interval of the difference excludes zero.

A null result was accepted as a valid outcome from the start.
