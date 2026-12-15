# Zweite Person für die Wortlisten-Prüfung: macht aus lexikon_ausdruecke.csv eine BLINDE Aufgabenliste
# (ohne die Spalte "passt" von Jonas), die das Label-Tool lexikon.html anzeigt.
#
# Start (aus dem Repo-Hauptordner):  python 03_analyse/labeln/lexikon_aufgaben.py
# Danach:  python 03_analyse/labeln/server.py  und  http://localhost:8767/lexikon.html  öffnen
# Schreibt:  lexikon_aufgaben.json   (id = Zeilennummer in lexikon_ausdruecke.csv)
import json
from pathlib import Path

import pandas as pd

HIER = Path(__file__).parent
tabelle = pd.read_csv(HIER / "lexikon_ausdruecke.csv", sep=";", encoding="utf-8-sig", dtype=str)
aufgaben = [{"id": str(i), "wortliste": z.wortliste, "frage": z.frage, "kontext": z.kontext}
            for i, z in tabelle.iterrows()]  # Ausdruck steht GROSS im Kontext, "passt" bleibt draußen
(HIER / "lexikon_aufgaben.json").write_text(json.dumps(aufgaben, ensure_ascii=False, indent=1), encoding="utf-8")
print(len(aufgaben), "Fundstellen in lexikon_aufgaben.json")
