# Schritt 2 (Stufe 0 + Effekte): Sagt ein Sprachmerkmal den Sieg vorher, wenn die Wettquote schon im Modell ist?
#
# Logistische Regression im Paardesign (siehe gemeinsam.py), eine Zeile pro Kampf:
#   P(A gewinnt) = sigmoid( b_quote * quote  +  b_merkmal * (Merkmal A - Merkmal B) )
# Stufe 0 ist dasselbe Modell nur mit der Quote. Ein Merkmal "wirkt", wenn das 95-%-Konfidenzintervall
# von b_merkmal die Null nicht enthält. Wir geben zwei Intervalle an:
#   - das übliche aus der Regression (Wald)
#   - ein Bootstrap-Intervall: 1000-mal Kämpfe mit Zurücklegen ziehen, neu schätzen, mittlere 95 % nehmen
# Die Korrektur für Mehrfachtests (Benjamini-Hochberg) passiert in 03_runden.py, wenn auch H4 da ist.
#
# Start (aus dem Repo-Hauptordner):  python 03_analyse/02_effekte.py      (ca. 1 Minute)
# Liest:     ergebnisse/merkmale.csv, Analysetabelle
# Schreibt:  ergebnisse/effekte.csv        ein Eintrag pro Hypothese, Merkmal und Textvariante
#            ergebnisse/stufe0.csv         wie gut die Quote allein ist
#            ergebnisse/beschreibung.csv   Mittelwerte der Merkmale bei Siegern und Verlierern

import numpy as np
import pandas as pd
import statsmodels.api as sm

from gemeinsam import ERGEBNISSE, lade_kaempfer, mache_paare, standardisiere

# (Hypothese, Merkmal, erwartete Richtung, konfirmatorisch?)
TESTS = [
    ("H1", "gewissheit", "+", True),
    ("H2", "hedges", "-", True),
    ("H1 Zusatz", "zukunft", "+", False),
    ("H1 Zusatz", "finish", "+", False),
    ("H5", "gegner_anteil", "-", False),
    ("H7", "nrc_fear", "-", False),
    ("H7", "nrc_joy", "+", False),
    ("H7", "vader", "+", False),
    ("H7", "nrc_anger", "?", False),
    ("weitere", "ich", "?", False),
    ("weitere", "wir", "?", False),
    ("weitere", "woerter", "?", False),
]
VARIANTEN = {"interview": "ganzes Interview", "antwort": "erste Antwort"}
BOOTSTRAP = 1000

kaempfer = lade_kaempfer()
alle_spalten = [f"{v}_{m}" for v in VARIANTEN for _, m, _, _ in TESTS]
paare = mache_paare(kaempfer, alle_spalten)
print(len(paare), "Kämpfe im Paardesign")


def schaetze(daten, spalten):
    # logistische Regression ohne Achsenabschnitt
    return sm.Logit(daten["y"], daten[spalten]).fit(disp=0)


def bootstrap_intervall(daten, spalten, ziel):
    rng = np.random.default_rng(42)
    werte = []
    for _ in range(BOOTSTRAP):
        stichprobe = daten.iloc[rng.integers(0, len(daten), len(daten))]
        try:
            werte.append(schaetze(stichprobe, spalten).params[ziel])
        except Exception:
            pass  # sehr selten: Modell konvergiert in einer Stichprobe nicht
    return np.percentile(werte, 2.5), np.percentile(werte, 97.5)


# ---------- Stufe 0: nur die Quote ----------
modell0 = schaetze(paare, ["quote"])
treffer0 = ((modell0.predict(paare[["quote"]]) > 0.5) == paare.y).mean()
stufe0 = pd.DataFrame([{
    "kaempfe": len(paare),
    "b_quote": modell0.params["quote"],  # 1,0 hieße: Quoten sind perfekt kalibriert
    "ki_unten": modell0.conf_int().loc["quote", 0],
    "ki_oben": modell0.conf_int().loc["quote", 1],
    "favorit_gewinnt_%": 100 * treffer0,
    "pseudo_r2": modell0.prsquared,
}])
stufe0.to_csv(ERGEBNISSE / "stufe0.csv", index=False)
print(stufe0.round(3).to_string(index=False))

# ---------- Effekte der Merkmale ----------
zeilen = []
for variante, varianten_name in VARIANTEN.items():
    for hypothese, merkmal, richtung, konfirmatorisch in TESTS:
        daten = paare[["y", "quote"]].copy()
        daten["merkmal"] = standardisiere(paare[f"{variante}_{merkmal}"])
        modell = schaetze(daten, ["quote", "merkmal"])
        b_unten, b_oben = bootstrap_intervall(daten, ["quote", "merkmal"], "merkmal")
        zeilen.append({
            "hypothese": hypothese, "merkmal": merkmal, "variante": varianten_name, "zielgroesse": "Sieg",
            "erwartet": richtung, "konfirmatorisch": konfirmatorisch,
            "b": modell.params["merkmal"], "odds_ratio": np.exp(modell.params["merkmal"]),
            "ki_unten": modell.conf_int().loc["merkmal", 0], "ki_oben": modell.conf_int().loc["merkmal", 1],
            "boot_unten": b_unten, "boot_oben": b_oben, "p": modell.pvalues["merkmal"],
            "kaempfe": len(daten),
        })
    print("fertig:", varianten_name, flush=True)

# ---------- H6: Hilft Zuversicht vor allem Außenseitern? (Wechselwirkung Gewissheit x Quote) ----------
# Pro Kämpfer gedacht: Effekt der Gewissheit = b_merkmal + b_wechsel * eigene Quote. Im Paardesign
# (A minus B, Quote von B = -Quote von A) wird daraus der Term  quote * (Gewissheit A + Gewissheit B).
# Nur so bleibt das Modell symmetrisch: Tauscht man die Ecken, drehen sich alle Vorzeichen um.
# (Differenz x Quote wäre falsch: Das Produkt ändert sich beim Tauschen nicht, das Ergebnis hinge an der Ecke.)
# Ein negativer Koeffizient heißt: Je größer der Außenseiter (Quote klein), desto mehr zählt die Gewissheit.
rot = kaempfer[kaempfer.ecke == "R"].set_index("fight_id")
blau = kaempfer[kaempfer.ecke == "B"].set_index("fight_id")
for variante, varianten_name in VARIANTEN.items():
    daten = paare[["y", "quote"]].copy()
    daten["merkmal"] = standardisiere(paare[f"{variante}_gewissheit"])
    spalte = f"{variante}_gewissheit"
    summe = (rot[spalte] + blau[spalte]).loc[paare.index] / kaempfer[spalte].std()
    daten["merkmal_x_quote"] = daten.quote * summe
    spalten = ["quote", "merkmal", "merkmal_x_quote"]
    modell = schaetze(daten, spalten)
    b_unten, b_oben = bootstrap_intervall(daten, spalten, "merkmal_x_quote")
    zeilen.append({
        "hypothese": "H6", "merkmal": "gewissheit x quote", "variante": varianten_name, "zielgroesse": "Sieg",
        "erwartet": "-", "konfirmatorisch": False,
        "b": modell.params["merkmal_x_quote"], "odds_ratio": np.exp(modell.params["merkmal_x_quote"]),
        "ki_unten": modell.conf_int().loc["merkmal_x_quote", 0], "ki_oben": modell.conf_int().loc["merkmal_x_quote", 1],
        "boot_unten": b_unten, "boot_oben": b_oben, "p": modell.pvalues["merkmal_x_quote"], "kaempfe": len(daten),
    })

effekte = pd.DataFrame(zeilen)
effekte.to_csv(ERGEBNISSE / "effekte.csv", index=False)

# ---------- Beschreibung: Mittelwerte bei Siegern und Verlierern (ohne Quote, nur zum Anschauen) ----------
beschreibung = kaempfer.groupby("sieg")[alle_spalten].mean().T
beschreibung.columns = ["verlierer", "sieger"]
beschreibung["differenz"] = beschreibung.sieger - beschreibung.verlierer
beschreibung.index.name = "merkmal"
beschreibung.reset_index().to_csv(ERGEBNISSE / "beschreibung.csv", index=False)

print()
print(effekte[["hypothese", "merkmal", "variante", "odds_ratio", "ki_unten", "ki_oben", "p"]].round(3).to_string(index=False))
