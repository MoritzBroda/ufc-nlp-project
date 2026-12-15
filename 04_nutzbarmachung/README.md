# 04 Deployment

This phase makes the results easy to check and to reuse.

## Tables and figures of the paper

`paper/erzeuge_tabellen_abbildungen.py` creates the LaTeX tables in `paper/tables/` and the figures in `paper/images/` directly from `03_analyse/ergebnisse/`.

```bash
python 04_nutzbarmachung/paper/erzeuge_tabellen_abbildungen.py
```

## Web app

The web app (in German) shows all results and lets you read each interview with the word-list hits highlighted, next to the LLM rating and its reason.

```bash
python 04_nutzbarmachung/webapp/bau_webapp.py
```

Then open `webapp/index.html` in a browser. No server is needed.
