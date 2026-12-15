# Auswertung der Zuversichts-Labels (H8, M3): Wie einig sind wir uns, und wie gut trifft das LLM uns?
#
#   1. Moritz gegen Jonas: Prozent gleich und Cohens Kappa (wie in uebereinstimmung.ipynb)
#   2. LLM (04_llm.py, Lauf 1, erste Antwort) gegen jeden von uns und gegen unsere gemeinsamen Labels
#      (nur Antworten, bei denen wir beide dasselbe gesagt haben)
#
# Vorher: beide labeln mit  python 03_analyse/labeln/server.py  (Namen "MO" und "Jonas")
# Start (aus dem Repo-Hauptordner):  python 03_analyse/labeln/auswertung.py
# Schreibt:  03_analyse/ergebnisse/labels_uebereinstimmung.json

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

HIER = Path(__file__).parent
ERGEBNISSE = HIER / "../ergebnisse"
AUF_DEUTSCH = {"low": "niedrig", "medium": "mittel", "high": "hoch", "unclear": "unklar"}


def lade(name):
    datei = HIER / f"labels_{name}.json"
    return json.loads(datei.read_text(encoding="utf-8")) if datei.exists() else {}


stichprobe = [e["fall"] for e in json.loads((HIER / "stichprobe.json").read_text(encoding="utf-8"))]
moritz, jonas = lade("MO"), lade("Jonas")
roh = pd.read_json(ERGEBNISSE / "llm_roh.jsonl", lines=True)
llm = roh[(roh.lauf == 1) & (roh.variante == "antwort")].set_index("fall").confidence.map(AUF_DEUTSCH).to_dict()


def vergleiche(a, b, name):
    # nur Fälle, die beide haben
    faelle = [f for f in stichprobe if f in a and f in b]
    if len(faelle) < 5:
        return {"vergleich": name, "faelle": len(faelle), "status": "noch zu wenige Labels"}
    la, lb = [a[f] for f in faelle], [b[f] for f in faelle]
    return {
        "vergleich": name, "faelle": len(faelle),
        "gleich_%": round(100 * sum(x == y for x, y in zip(la, lb)) / len(faelle), 1),
        "kappa": round(cohen_kappa_score(la, lb), 2),
        "tabelle": pd.crosstab(pd.Series(la, name="zeile"), pd.Series(lb, name="spalte")).to_dict(),
    }


gemeinsam = {f: moritz[f] for f in moritz if f in jonas and moritz[f] == jonas[f]}
ergebnis = {
    "stand": {"MO": len(moritz), "Jonas": len(jonas), "stichprobe": len(stichprobe)},
    "vergleiche": [
        vergleiche(moritz, jonas, "Moritz vs. Jonas"),
        vergleiche(moritz, llm, "Moritz vs. LLM"),
        vergleiche(jonas, llm, "Jonas vs. LLM"),
        vergleiche(gemeinsam, llm, "gemeinsame Labels vs. LLM"),
    ],
}
(ERGEBNISSE / "labels_uebereinstimmung.json").write_text(json.dumps(ergebnis, indent=1, ensure_ascii=False), encoding="utf-8")
for v in ergebnis["vergleiche"]:
    print(v["vergleich"], "|", v["faelle"], "Fälle |", v.get("gleich_%", "-"), "% gleich | Kappa", v.get("kappa", v.get("status")))
