# Prüfung der Wortlisten pro Ausdruck (Validität Stufe 1, H1/H2)
#
# Ein Pilotlauf hat gezeigt: Wenige Ausdrücke machen den Großteil der Treffer aus ("i think" allein 29 % der
# Hedges), und viele davon sind in gesprochener Sprache oft Füllwörter. Deshalb prüfen wir die häufigsten
# Ausdrücke einzeln: pro Ausdruck 10 zufällige Fundstellen, von Hand beurteilt, OHNE Ergebnis, Quote oder Namen.
#
# Regel (vor dem Labeln festgelegt): Ein Ausdruck bleibt in der Wortliste, wenn mindestens 5 von 10
# Fundstellen tatsächlich Gewissheit bzw. Unsicherheit über den Kampf oder sich selbst ausdrücken.
# 01_merkmale.py liest die ausgefüllte Datei und streicht die übrigen Ausdrücke (Version 2 der Wortlisten).
#
# Start (aus dem Repo-Hauptordner):  python 03_analyse/labeln/lexikon_ausdruecke.py
# Schreibt:  03_analyse/labeln/lexikon_ausdruecke.csv   Spalte "passt" mit ja/nein füllen
#            (Excel: als CSV UTF-8 speichern)

import random
import re
from pathlib import Path

import pandas as pd

HIER = Path(__file__).parent
DATEI = HIER / "lexikon_ausdruecke.csv"
PRO_AUSDRUCK = 10
FENSTER = 15  # Wörter Kontext links und rechts

# die 10 häufigsten Ausdrücke je Liste (zusammen rund 90 % der Treffer, siehe ergebnisse/lexikon_haeufigkeit.csv)
AUSDRUECKE = {
    "gewissheit": ["i know", "definitely", "ready", "obviously", "of course", "sure", "for sure", "easy",
                   "absolutely", "confident"],
    "hedges": ["i think", "kind of", "try", "i don't know", "a little bit", "i feel like", "maybe", "probably",
               "i guess", "i believe"],
}
# 01_merkmale.py vergleicht einzelne Wörter auch über die Grundform, "try" trifft also auch "tried"
FORMEN = {"try": ["try", "tries", "tried", "trying"], "easy": ["easy", "easier", "easiest"]}
FRAGE = {"gewissheit": "Drückt der Ausdruck hier Gewissheit/Bestimmtheit aus?",
         "hedges": "Drückt der Ausdruck hier Unsicherheit/Einschränkung aus?"}
VERNEINUNG = {"not", "n't", "never", "no", "don't", "didn't", "isn't", "wasn't", "ain't"}

if DATEI.exists():
    raise SystemExit(f"{DATEI} gibt es schon, nicht überschreiben (sonst sind die Labels weg).")

tabelle = pd.read_csv(HIER / "../../02_datenbereitstellung/data/analyse/analysetabelle.csv")
tabelle = tabelle[tabelle.wertbar]
texte = [(z.fall, str(z.text_interview).lower().replace("’", "'").split()) for z in tabelle.itertuples()]

random.seed(11)
zeilen = []
for liste, ausdruecke in AUSDRUECKE.items():
    for ausdruck in ausdruecke:
        varianten = [[f] for f in FORMEN[ausdruck]] if ausdruck in FORMEN else [ausdruck.split()]
        fundstellen = []
        for fall, woerter in texte:
            sauber = [re.sub(r"[^\w']", "", w) for w in woerter]
            for i in range(len(sauber)):
                teile = next((v for v in varianten if sauber[i:i + len(v)] == v), None)
                if teile is None:
                    continue
                if i > 0 and sauber[i - 1] in VERNEINUNG:
                    continue
                if ausdruck == "sure" and sauber[i - 1:i] == ["for"]:
                    continue  # "for sure" ist ein eigener Ausdruck (01_merkmale.py nimmt den längeren Treffer)
                links = " ".join(woerter[max(0, i - FENSTER):i])
                treffer = " ".join(woerter[i:i + len(teile)]).upper()
                rechts = " ".join(woerter[i + len(teile):i + len(teile) + FENSTER])
                fundstellen.append((fall, f"{links} {treffer} {rechts}"))
        for fall, kontext in random.sample(fundstellen, min(PRO_AUSDRUCK, len(fundstellen))):
            zeilen.append({"wortliste": liste, "ausdruck": ausdruck, "frage": FRAGE[liste], "fall": fall,
                           "kontext": kontext, "passt": ""})

tabelle_aus = pd.DataFrame(zeilen).sample(frac=1, random_state=3)  # gemischt, damit man nicht "im Block" urteilt
tabelle_aus.to_csv(DATEI, index=False, encoding="utf-8-sig", sep=";")
print(len(tabelle_aus), "Fundstellen gespeichert in", DATEI)
