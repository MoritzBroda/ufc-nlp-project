# Schritt 4c: "Fightin' Words" (Monroe, Colaresi & Quinn 2008): Welche Wörter benutzt eine Gruppe auffällig oft?
#
# Für jedes Wort vergleichen wir, wie häufig es bei Gruppe 1 und Gruppe 2 ist (Log-Odds-Ratio). Seltene Wörter
# hätten sonst riesige Unterschiede durch Zufall. Deshalb rechnen wir zu beiden Gruppen "Vorwissen" dazu:
# die Häufigkeit des Worts im ganzen Korpus (informativer Dirichlet-Prior). Das Ergebnis ist ein z-Wert:
#   z > 0  Wort typisch für Gruppe 1,  z < 0  typisch für Gruppe 2,  |z| > 1,96 entspricht grob p < 0,05.
#
# Zwei Vergleiche:
#   1. Sieger gegen Verlierer
#   2. Besser als erwartet (Außenseiter, die gewinnen) gegen schlechter als erwartet (Favoriten, die verlieren).
#      Das ist der Vergleich, der zur Forschungsfrage passt, weil die Quote mitgedacht ist.
#
# Start (aus dem Repo-Hauptordner):  python 03_analyse/06_fightin_words.py      (wenige Sekunden)
# Schreibt:  ergebnisse/fightin_words.csv   alle Wörter mit z-Wert pro Vergleich und Textvariante

import math
import re
from collections import Counter

import pandas as pd

from gemeinsam import ERGEBNISSE, lade_kaempfer

MINDESTENS = 20  # Wörter, die insgesamt seltener vorkommen, lassen wir weg

kaempfer = lade_kaempfer()
kaempfer["besser_als_erwartet"] = (kaempfer.sieg == 1) & (kaempfer.p_quote < 0.5)
kaempfer["schlechter_als_erwartet"] = (kaempfer.sieg == 0) & (kaempfer.p_quote > 0.5)


def zaehle_woerter(texte):
    zaehler = Counter()
    for text in texte:
        zaehler.update(re.findall(r"[a-z']+", str(text).lower()))
    return zaehler


def fightin_words(texte1, texte2):
    z1, z2 = zaehle_woerter(texte1), zaehle_woerter(texte2)
    prior = z1 + z2  # Vorwissen: Häufigkeit im ganzen Korpus
    n1, n2, a0 = sum(z1.values()), sum(z2.values()), sum(prior.values())
    zeilen = []
    for wort, a in prior.items():
        if a < MINDESTENS:
            continue
        y1, y2 = z1[wort], z2[wort]
        delta = math.log((y1 + a) / (n1 + a0 - y1 - a)) - math.log((y2 + a) / (n2 + a0 - y2 - a))
        varianz = 1 / (y1 + a) + 1 / (y2 + a)
        zeilen.append({"wort": wort, "z": delta / math.sqrt(varianz), "anzahl_1": y1, "anzahl_2": y2})
    return pd.DataFrame(zeilen)


VERGLEICHE = {
    "Sieger vs. Verlierer": (kaempfer.sieg == 1, kaempfer.sieg == 0),
    "besser vs. schlechter als erwartet": (kaempfer.besser_als_erwartet, kaempfer.schlechter_als_erwartet),
}
ergebnis = []
for name, (gruppe1, gruppe2) in VERGLEICHE.items():
    for variante, spalte in [("ganzes Interview", "text_interview"), ("erste Antwort", "text_erste_antwort")]:
        tabelle = fightin_words(kaempfer[gruppe1][spalte], kaempfer[gruppe2][spalte])
        tabelle["vergleich"] = name
        tabelle["variante"] = variante
        tabelle["kaempfer_1"] = int(gruppe1.sum())
        tabelle["kaempfer_2"] = int(gruppe2.sum())
        ergebnis.append(tabelle)
        oben = tabelle.nlargest(10, "z").wort.tolist()
        unten = tabelle.nsmallest(10, "z").wort.tolist()
        print(f"{name} | {variante} | {gruppe1.sum()} vs {gruppe2.sum()} Kämpfer")
        print("   Gruppe 1:", ", ".join(oben))
        print("   Gruppe 2:", ", ".join(unten))

pd.concat(ergebnis).to_csv(ERGEBNISSE / "fightin_words.csv", index=False)
