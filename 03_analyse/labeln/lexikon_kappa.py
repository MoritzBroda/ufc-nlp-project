# Wortlisten-Prüfung: Stimmen Jonas (Spalte "passt" in lexikon_ausdruecke.csv) und die zweite Person
# (labels_lexikon_<name>.json aus lexikon.html) überein? Und würde mit ihren Labels dasselbe gestrichen?
#
# Start (aus dem Repo-Hauptordner):  python 03_analyse/labeln/lexikon_kappa.py MO
# Schreibt:  ergebnisse/lexikon_kappa.json
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

HIER = Path(__file__).parent
name = sys.argv[1] if len(sys.argv) > 1 else "MO"

tabelle = pd.read_csv(HIER / "lexikon_ausdruecke.csv", sep=";", encoding="utf-8-sig", dtype=str)
tabelle["jonas"] = tabelle.passt.str.strip().str.lower()
zweite = json.loads((HIER / f"labels_lexikon_{name}.json").read_text(encoding="utf-8"))
tabelle["zweite"] = [zweite.get(str(i)) for i in tabelle.index]
fehlen = tabelle.zweite.isna().sum()
if fehlen:
    print(f"Achtung: {fehlen} von {len(tabelle)} Fundstellen noch nicht gelabelt, ausgewertet wird nur der Rest.")
t = tabelle.dropna(subset=["zweite"])

gleich = (t.jonas == t.zweite).mean()
kappa = cohen_kappa_score(t.jonas, t.zweite)
print(f"Übereinstimmung {gleich:.0%}, Kappa {kappa:.2f}  ({len(t)} Fundstellen)")

# pro Ausdruck: Treffer "ja" von beiden und die Entscheidung nach der Regel (mindestens die Hälfte)
pro = t.groupby(["wortliste", "ausdruck"]).agg(n=("jonas", "size"), ja_jonas=("jonas", lambda s: (s == "ja").sum()),
                                                ja_zweite=("zweite", lambda s: (s == "ja").sum()))
pro["bleibt_jonas"] = pro.ja_jonas * 2 >= pro.n
pro["bleibt_zweite"] = pro.ja_zweite * 2 >= pro.n
print(pro.to_string())
anders = pro[pro.bleibt_jonas != pro.bleibt_zweite].index.tolist()
print("Entscheidung verschieden bei:", anders or "keinem Ausdruck")

ergebnis = {"name": name, "fundstellen": int(len(t)), "uebereinstimmung": round(gleich, 3), "kappa": round(kappa, 3),
            "entscheidung_verschieden": [list(a) for a in anders],
            "pro_ausdruck": json.loads(pro.reset_index().to_json(orient="records"))}
(HIER / "../ergebnisse/lexikon_kappa.json").write_text(json.dumps(ergebnis, ensure_ascii=False, indent=1), encoding="utf-8")
