# Zieht die 50 ersten Antworten, die wir beide von Hand auf Zuversicht labeln (für H8: LLM gegen Menschen).
# Nur Antworten mit mindestens 15 Wörtern, sonst gibt es nichts zu beurteilen. Zufällig, aber fest (seed),
# damit jeder dieselbe Stichprobe bekommt. Ergebnis, Quote und Namen kommen NICHT in die Datei: wir labeln blind.
#
# Start (aus dem Repo-Hauptordner):  python 03_analyse/labeln/stichprobe.py
# Schreibt:  03_analyse/labeln/stichprobe.json

import json
from pathlib import Path

import pandas as pd

HIER = Path(__file__).parent
tabelle = pd.read_csv(HIER / "../../02_datenbereitstellung/data/analyse/analysetabelle.csv")
tabelle = tabelle[tabelle.wertbar & (tabelle.woerter_erste_antwort >= 15)]

stichprobe = tabelle.sample(50, random_state=7)
eintraege = [{"fall": z.fall, "frage": z.erste_frage, "antwort": z.text_erste_antwort} for z in stichprobe.itertuples()]

with open(HIER / "stichprobe.json", "w", encoding="utf-8") as datei:
    json.dump(eintraege, datei, ensure_ascii=False, indent=1)
print(len(eintraege), "Antworten gespeichert in", HIER / "stichprobe.json")
