# Schreibt die Labels aus den Tools korrekt.html und fehler.html zurück in die Ergebnis-Dateien:
#   labels_korrekt_<name>.json  ->  ergebnisse/lexikon_stichprobe.csv, Spalte "korrekt" (ja/nein)
#   labels_fehler_<name>.json   ->  ergebnisse/fehleranalyse.csv, Spalte "fehlertyp" ("Typ" oder "Typ | Notiz"),
#                                   für alle Zeilen desselben Kampfes
#
# Start (aus dem Repo-Hauptordner):  python 03_analyse/labeln/hand_uebernehmen.py MO
# Danach:  python 03_analyse/08_validitaet.py  und  python 04_nutzbarmachung/webapp/bau_webapp.py
import json
import sys
from pathlib import Path

import pandas as pd

HIER = Path(__file__).parent
ERGEBNISSE = HIER / "../ergebnisse"
name = sys.argv[1] if len(sys.argv) > 1 else "MO"

datei = HIER / f"labels_korrekt_{name}.json"
if datei.exists():
    labels = json.loads(datei.read_text(encoding="utf-8"))
    lexikon = pd.read_csv(ERGEBNISSE / "lexikon_stichprobe.csv", dtype={"korrekt": str})
    lexikon["korrekt"] = [labels.get(str(i), "") for i in lexikon.index]
    lexikon.to_csv(ERGEBNISSE / "lexikon_stichprobe.csv", index=False)
    print(f"korrekt: {sum(lexikon.korrekt != '')} von {len(lexikon)} Treffern eingetragen")

datei = HIER / f"labels_fehler_{name}.json"
if datei.exists():
    labels = json.loads(datei.read_text(encoding="utf-8"))
    text = {k: v["typ"] + (f" | {v['notiz']}" if v.get("notiz") else "") for k, v in labels.items()}
    fehler = pd.read_csv(ERGEBNISSE / "fehleranalyse.csv", dtype={"fehlertyp": str})
    fehler["fehlertyp"] = fehler.fight_id.map(text).fillna("")
    fehler.to_csv(ERGEBNISSE / "fehleranalyse.csv", index=False)
    print(f"fehlertyp: {len(text)} Kämpfe eingetragen ({sum(fehler.fehlertyp != '')} von {len(fehler)} Zeilen)")
