# Schritt 3 (H4): Hängt die Sprache mit der Leistung pro Runde zusammen, und wird das über den Kampf schwächer?
#
# Zielgröße: Strike-Differenz PRO MINUTE (signifikante Treffer A minus B je Minute Rundendauer, Nenner mindestens
# 1 Minute) aus runden_lang.csv. So festgelegt, weil die letzte Runde eines Abbruchs kürzer als 5 Minuten ist.
# Robustheit (ergebnisse/runden_robustheit.csv): rohe Strike-Differenz und Trend ohne Abbruchrunden.
# Paardesign wie in gemeinsam.py: eine Zeile pro Kampf und Runde, Merkmal = A minus B, Quote als Kontrolle.
#   1. Pro Runde eine lineare Regression:   Strike-Differenz = b_quote * quote + b_merkmal * merkmal
#   2. Trend über die Runden 1-3 in einem Modell:   ... + b_trend * merkmal * (Runde - 1)
#      H4 sagt: der Effekt ist in Runde 1 am größten und wird kleiner, b_trend hat also das Gegenvorzeichen.
#      Standardfehler "geclustert" nach Kampf, weil die Runden eines Kampfes nicht unabhängig sind.
#   3. Zum Vergleich: Strike-Differenz über den ganzen Kampf als zweite Zielgröße.
# Wichtig für die Deutung: Runde 3 gibt es nur in Kämpfen, die nicht vorher beendet wurden (Selektion).
#
# Am Ende: Korrektur für Mehrfachtests (Benjamini-Hochberg) über H1, H2, H4. 07_methodenvergleich.py nimmt H3 dazu
# und rechnet die Korrektur über die ganze Familie neu, also danach immer auch 07 laufen lassen.
#
# Start (aus dem Repo-Hauptordner):  python 03_analyse/03_runden.py      (wenige Sekunden)
# Liest:     runden_lang.csv, ergebnisse/merkmale.csv, ergebnisse/effekte.csv (aus 02_effekte.py)
# Schreibt:  ergebnisse/runden.csv        Effekt pro Runde und Merkmal
#            ergebnisse/runden_trend.csv  Trend über die Runden
#            ergebnisse/runden_robustheit.csv  Trend mit roher Differenz und ohne Abbruchrunden
#            ergebnisse/hypothesen.csv    alle Tests mit korrigiertem p-Wert (q) für die konfirmatorischen

import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from gemeinsam import DATEN, ERGEBNISSE, lade_kaempfer, mache_paare, standardisiere

MERKMALE = ["gewissheit", "hedges", "zukunft", "gegner_anteil", "vader", "nrc_fear", "nrc_joy"]
KONFIRMATORISCH = ["gewissheit", "hedges"]  # H4 wird mit den Merkmalen aus H1 und H2 getestet
VARIANTEN = {"interview": "ganzes Interview", "antwort": "erste Antwort"}

kaempfer = lade_kaempfer()
spalten = [f"{v}_{m}" for v in VARIANTEN for m in MERKMALE] + ["strike_diff_gesamt"]
paare = mache_paare(kaempfer, spalten)
paare["strike_diff_gesamt"] = paare.strike_diff_gesamt / 2  # A-B minus B-A = 2 * (A-B), zurück auf A-B
for spalte in spalten[:-1]:
    paare[spalte] = standardisiere(paare[spalte])

# Runden der roten Ecke (A): strike_diff ist dort schon "A minus B"
runden = pd.read_csv(DATEN / "runden_lang.csv")
runden = runden[runden.ecke == "R"][["fight_id", "round_no", "strike_diff", "strike_diff_pro_min", "abbruchrunde"]]
ZIEL = "strike_diff_pro_min"  # Hauptmaß, vorab festgelegt
runden = runden.merge(paare.reset_index(), on="fight_id")
print(runden.groupby("round_no").size().rename("kaempfe").to_string())

zeilen = []
trend = []
robust = []
for variante, varianten_name in VARIANTEN.items():
    for merkmal in MERKMALE:
        x = f"{variante}_{merkmal}"
        # 1. pro Runde
        for runde in sorted(runden.round_no.unique()):
            daten = runden[runden.round_no == runde]
            modell = sm.OLS(daten[ZIEL], daten[["quote", x]]).fit(cov_type="HC1")
            zeilen.append({"merkmal": merkmal, "variante": varianten_name, "runde": int(runde),
                           "b": modell.params[x], "ki_unten": modell.conf_int().loc[x, 0],
                           "ki_oben": modell.conf_int().loc[x, 1], "p": modell.pvalues[x], "kaempfe": len(daten)})
        # 2. Trend über Runde 1-3
        daten = runden[runden.round_no <= 3].copy()
        daten["merkmal_x_runde"] = daten[x] * (daten.round_no - 1)
        modell = sm.OLS(daten[ZIEL], daten[["quote", x, "merkmal_x_runde"]]).fit(
            cov_type="cluster", cov_kwds={"groups": daten.fight_id})
        # 3. ganzer Kampf
        gesamt = sm.OLS(paare.strike_diff_gesamt, paare[["quote", x]]).fit(cov_type="HC1")
        trend.append({"merkmal": merkmal, "variante": varianten_name,
                      "b_runde1": modell.params[x], "b_trend": modell.params["merkmal_x_runde"],
                      "ki_unten": modell.conf_int().loc["merkmal_x_runde", 0],
                      "ki_oben": modell.conf_int().loc["merkmal_x_runde", 1], "p": modell.pvalues["merkmal_x_runde"],
                      "b_gesamt": gesamt.params[x], "p_gesamt": gesamt.pvalues[x], "zeilen": len(daten)})

        # Robustheit: dasselbe Trendmodell mit roher Differenz und ohne Abbruchrunden
        for name, ziel, auswahl in [("rohe Strike-Differenz", "strike_diff", daten.index),
                                    ("ohne Abbruchrunden", ZIEL, daten.index[~daten.abbruchrunde.astype(bool)])]:
            d = daten.loc[auswahl]
            m = sm.OLS(d[ziel], d[["quote", x, "merkmal_x_runde"]]).fit(cov_type="cluster", cov_kwds={"groups": d.fight_id})
            robust.append({"merkmal": merkmal, "variante": varianten_name, "pruefung": name,
                           "b_trend": m.params["merkmal_x_runde"], "ki_unten": m.conf_int().loc["merkmal_x_runde", 0],
                           "ki_oben": m.conf_int().loc["merkmal_x_runde", 1], "p": m.pvalues["merkmal_x_runde"],
                           "zeilen": len(d)})

runden_tab = pd.DataFrame(zeilen)
pd.DataFrame(robust).to_csv(ERGEBNISSE / "runden_robustheit.csv", index=False)
trend_tab = pd.DataFrame(trend)
runden_tab.to_csv(ERGEBNISSE / "runden.csv", index=False)
trend_tab.to_csv(ERGEBNISSE / "runden_trend.csv", index=False)

# ---------- alle Hypothesen zusammen, Benjamini-Hochberg über die konfirmatorischen ----------
effekte = pd.read_csv(ERGEBNISSE / "effekte.csv")
h4 = trend_tab.rename(columns={"b_trend": "b", "zeilen": "kaempfe"})
h4 = h4.assign(hypothese="H4", zielgroesse="Strike-Differenz pro Minute und Runde (Trend)", erwartet="Gegenvorzeichen",
               konfirmatorisch=(h4.merkmal.isin(KONFIRMATORISCH)) & (h4.variante == "ganzes Interview"))
h4 = h4[["hypothese", "merkmal", "variante", "zielgroesse", "erwartet", "konfirmatorisch",
         "b", "ki_unten", "ki_oben", "p", "kaempfe"]]
hypothesen = pd.concat([effekte, h4], ignore_index=True)
konf = hypothesen.konfirmatorisch.astype(bool)
hypothesen.loc[konf, "q"] = multipletests(hypothesen.loc[konf, "p"], method="fdr_bh")[1]
hypothesen.to_csv(ERGEBNISSE / "hypothesen.csv", index=False)

print()
print("Effekt pro Runde (ganzes Interview), Strike-Differenz je Standardabweichung Merkmal:")
print(runden_tab[runden_tab.variante == "ganzes Interview"].pivot(index="merkmal", columns="runde", values="b").round(2))
print()
print(trend_tab.round(3).to_string(index=False))
print()
print("Konfirmatorische Tests nach Benjamini-Hochberg:")
print(hypothesen[konf][["hypothese", "merkmal", "variante", "b", "p", "q"]].round(3).to_string(index=False))
