# Sammelt alle Ergebnisse aus 03_analyse/ergebnisse/ und die Analysetabelle in EINE Datei daten.js,
# die index.html liest. Danach index.html einfach im Browser öffnen (Doppelklick genügt, kein Server nötig).
#
# Start (aus dem Repo-Hauptordner, nach den Skripten in 03_analyse/):  python 04_nutzbarmachung/webapp/bau_webapp.py
# Schreibt:  04_nutzbarmachung/webapp/daten.js   (enthält Interviewtexte, deshalb nicht öffentlich teilen)

import json
from datetime import date
from pathlib import Path

import pandas as pd

HIER = Path(__file__).parent
REPO = HIER / "../.."
ERG = REPO / "03_analyse/ergebnisse"
ANALYSE = REPO / "02_datenbereitstellung/data/analyse"


def csv(name, ordner=ERG):
    datei = ordner / name
    # über to_json, damit fehlende Werte als null (nicht NaN) in der Datei landen
    return json.loads(pd.read_csv(datei).to_json(orient="records")) if datei.exists() else []


def js(name):
    datei = ERG / name
    return json.loads(datei.read_text(encoding="utf-8")) if datei.exists() else None


# ---------- Kämpfer-Tabelle: Analysetabelle + Merkmale + LLM ----------
kaempfer = pd.read_csv(ANALYSE / "analysetabelle.csv")
kaempfer = kaempfer.merge(pd.read_csv(ERG / "merkmale.csv"), on="fall", how="left")
if (ERG / "llm.csv").exists():
    kaempfer = kaempfer.merge(pd.read_csv(ERG / "llm.csv"), on="fall", how="left")
llm_gruende = {}
if (ERG / "llm_roh.jsonl").exists():
    roh = pd.read_json(ERG / "llm_roh.jsonl", lines=True)
    for z in roh[roh.lauf == 1].itertuples():
        llm_gruende[f"{z.fall}|{z.variante}"] = z.reason

# ---------- Urteil pro Hypothese ----------
hypothesen = pd.read_csv(ERG / "hypothesen.csv") if (ERG / "hypothesen.csv").exists() else pd.DataFrame()
vergleiche = pd.read_csv(ERG / "vergleiche.csv") if (ERG / "vergleiche.csv").exists() else pd.DataFrame()


def urteil(zeile):
    richtung_passt = (zeile.erwartet == "+" and zeile.b > 0) or (zeile.erwartet == "-" and zeile.b < 0) or \
                     zeile.erwartet in ("?", "Gegenvorzeichen")
    if zeile.konfirmatorisch:
        if pd.notna(zeile.q) and zeile.q < 0.05:
            return "bestätigt" if richtung_passt else "signifikant, aber Gegenrichtung"
        return "nicht bestätigt"
    if zeile.p < 0.05:
        return "Hinweis (explorativ)" if richtung_passt else "Hinweis, Gegenrichtung (explorativ)"
    return "kein Effekt"


if len(hypothesen):
    hypothesen["urteil"] = hypothesen.apply(urteil, axis=1)

# Zahlen aus der Sprechertrennung (02_datenbereitstellung/README.md und sprechertrennung/uebereinstimmung.ipynb)
sprechertrennung = [
    {"vergleich": "Mensch vs. Mensch (6 Videos)", "gleich_%": 94.6, "kappa": 0.92},
    {"vergleich": "WhisperX wortgenau + pyannote, Rollen automatisch", "gleich_%": 91.2, "kappa": 0.87},
    {"vergleich": "pyannote allein", "gleich_%": 88.8, "kappa": 0.84},
    {"vergleich": "erster Versuch: Whisper-Segmente", "gleich_%": 74.4, "kappa": 0.61},
]

daten = {
    "stand": date.today().isoformat(),
    "filter": csv("filter.csv", ANALYSE),
    "kaempfer": json.loads(kaempfer.to_json(orient="records")),
    "llm_gruende": llm_gruende,
    "lexika": js("lexika.json"),
    "lexikon_haeufigkeit": csv("lexikon_haeufigkeit.csv"),
    "lexikon_stichprobe": csv("lexikon_stichprobe.csv"),
    "lexikon_pruefung": csv("lexikon_pruefung.csv"),
    "lexikon_praezision": csv("lexikon_praezision.csv"),
    "lexikon_kappa": json.loads((ERG / "lexikon_kappa.json").read_text(encoding="utf-8")) if (ERG / "lexikon_kappa.json").exists() else {},
    "stufe0": csv("stufe0.csv"),
    "hypothesen": json.loads(hypothesen.to_json(orient="records")) if len(hypothesen) else [],
    "beschreibung": csv("beschreibung.csv"),
    "runden": csv("runden.csv"),
    "runden_trend": csv("runden_trend.csv"),
    "runden_robustheit": csv("runden_robustheit.csv"),
    "methoden": csv("methodenvergleich.csv"),
    "vergleiche": json.loads(vergleiche.to_json(orient="records")) if len(vergleiche) else [],
    "fightin_words": csv("fightin_words.csv"),
    "permutation": csv("permutation.csv"),
    "fehleranalyse": csv("fehleranalyse.csv"),
    "fehlertypen": csv("fehlertypen.csv"),
    "fehlertypen_hand": csv("fehlertypen_hand.csv"),
    "llm_pruefung": js("llm_pruefung.json"),
    "labels": js("labels_uebereinstimmung.json"),
    "sprechertrennung": sprechertrennung,
}

text = json.dumps(daten, ensure_ascii=False, default=str)
(HIER / "daten.js").write_text("const DATEN = " + text + ";\n", encoding="utf-8")
print("geschrieben:", HIER / "daten.js", f"({len(text) / 1e6:.1f} MB)")
