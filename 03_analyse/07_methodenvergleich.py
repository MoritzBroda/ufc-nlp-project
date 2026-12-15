# Schritt 4d: Methodenvergleich Stufe 0-4 auf denselben Folds (H3 und H8)
#
# Aufgabe für alle Stufen gleich: Gewinnt A? (Paardesign, siehe gemeinsam.py). Jede Stufe bekommt die Quote
# und zusätzlich ihre Sprachmerkmale, immer als Differenz A minus B:
#   Stufe 0  nur Quote                                   (Basis)
#   Stufe 1  Wortlisten, VADER, NRC  (01_merkmale.py)    17 Merkmale
#   Stufe 2  TF-IDF über Wörter und Wortpaare            tausende Merkmale, nur auf den Trainingstexten gelernt
#   Stufe 3  Embeddings  (05_embeddings.py)              768 Zahlen
#   Stufe 4  LLM-Zuversicht und Gemütslage (04_llm.py)   3 Merkmale
# Bewertung: 10-mal wiederholte 5-fache Kreuzvalidierung, für jede Stufe und Textvariante dieselben Folds.
#   Log-Loss (kleiner = besser; bestraft auch zu selbstsichere Vorhersagen), AUC (0,5 = Zufall), Trefferquote.
# "Sprache hilft", wenn der Log-Loss kleiner ist als bei Stufe 0 und das 95-%-Bootstrap-Intervall der
# Differenz die Null nicht enthält.
#   H3: erste Antwort gegen ganzes Interview, pro Stufe
#   H8: Stufe 4 (LLM) gegen Stufe 1 (Wortlisten)
#
# Start (aus dem Repo-Hauptordner):  python 03_analyse/07_methodenvergleich.py      (ca. 5 Minuten)
# Liest:     merkmale.csv, llm.csv, embeddings_*.npy aus ergebnisse/
# Schreibt:  ergebnisse/methodenvergleich.csv   Qualität und Zeit pro Stufe und Textvariante
#            ergebnisse/vergleiche.csv          Differenzen mit Bootstrap-Intervall (Stufe vs. 0, H3, H8)
#            ergebnisse/vorhersagen.csv         Vorhersage jeder Stufe pro Kampf (für die Fehleranalyse)

import json
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import log_loss
from sklearn.model_selection import RepeatedStratifiedKFold

from gemeinsam import ERGEBNISSE, bewerte, kreuzvalidierung, lade_kaempfer, mache_paare, standardisiere

STUFE1 = ["gewissheit", "hedges", "zukunft", "finish", "gegner_anteil", "ich", "wir", "woerter", "vader",
          "nrc_fear", "nrc_joy", "nrc_anticipation", "nrc_trust", "nrc_anger", "nrc_sadness", "nrc_positive",
          "nrc_negative"]
STUFE4 = ["llm_zuversicht", "llm_angespannt", "llm_locker"]
VARIANTEN = {"antwort": ("erste Antwort", "text_erste_antwort"), "interview": ("ganzes Interview", "text_interview")}
STUFEN = ["0 Quote", "1 Wortlisten", "2 TF-IDF", "3 Embeddings", "4 LLM"]

# ---------- Daten: eine Zeile pro Kampf ----------
kaempfer = lade_kaempfer().merge(pd.read_csv(ERGEBNISSE / "llm.csv"), on="fall")
faelle = json.loads((ERGEBNISSE / "embeddings_faelle.json").read_text())
zahlen = [f"{v}_{m}" for v in VARIANTEN for m in STUFE1 + STUFE4]
paare = mache_paare(kaempfer, zahlen)
y = paare.y.values
quote = paare[["quote"]] * 10  # mal 10: siehe gemeinsam.kreuzvalidierung

# Texte und Embeddings von A (rote Ecke) und B (blaue Ecke), in der Reihenfolge der Kämpfe
rot = kaempfer[kaempfer.ecke == "R"].set_index("fight_id").loc[paare.index]
blau = kaempfer[kaempfer.ecke == "B"].set_index("fight_id").loc[paare.index]

# dieselben Folds für alle: 10 Wiederholungen mit je 5 Teilen
teiler = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=1).split(paare, y))
folds = [teiler[i:i + 5] for i in range(0, len(teiler), 5)]

zeiten = {"0 Quote": 0.0,
          "1 Wortlisten": json.loads((ERGEBNISSE / "zeit_stufe1.json").read_text())["sekunden_pro_kaempfer"] / 2,
          "3 Embeddings": json.loads((ERGEBNISSE / "zeit_stufe3.json").read_text())["sekunden_pro_kaempfer"] / 2}

ergebnisse, vorhersagen = [], {}
for variante, (varianten_name, textspalte) in VARIANTEN.items():
    # Stufe 0
    vorhersagen[("0 Quote", variante)] = kreuzvalidierung(quote, y, folds)

    # Stufe 1
    X = quote.copy()
    for m in STUFE1:
        X[m] = standardisiere(paare[f"{variante}_{m}"])
    vorhersagen[("1 Wortlisten", variante)] = kreuzvalidierung(X, y, folds)

    # Stufe 2: TF-IDF wird in jedem Fold nur auf den Trainingstexten gelernt
    texte_a, texte_b = rot[textspalte].fillna("").values, blau[textspalte].fillna("").values
    start = time.time()
    TfidfVectorizer(min_df=5).fit_transform(list(texte_a) + list(texte_b))
    zeiten[("2 TF-IDF", variante)] = (time.time() - start) / (2 * len(texte_a))

    def tfidf_fold(train, test):
        vektor = TfidfVectorizer(min_df=5, ngram_range=(1, 2), sublinear_tf=True, max_features=20000)
        vektor.fit(list(texte_a[train]) + list(texte_b[train]))
        differenz = vektor.transform(texte_a) - vektor.transform(texte_b)
        X_alle = sparse.hstack([sparse.csr_matrix(quote.values), differenz]).tocsr()
        return X_alle[train], X_alle[test]

    vorhersagen[("2 TF-IDF", variante)] = kreuzvalidierung(None, y, folds, mit_text=tfidf_fold)

    # Stufe 3: Embedding A minus Embedding B, jede der 768 Spalten standardisiert
    E = np.load(ERGEBNISSE / f"embeddings_{variante}.npy")
    zeile = {fall: i for i, fall in enumerate(faelle)}
    differenz = E[[zeile[f] for f in rot.fall]] - E[[zeile[f] for f in blau.fall]]
    differenz = differenz / differenz.std(axis=0)
    X = pd.concat([quote.reset_index(drop=True), pd.DataFrame(differenz)], axis=1)
    X.columns = X.columns.astype(str)
    vorhersagen[("3 Embeddings", variante)] = kreuzvalidierung(X, y, folds)

    # Stufe 4
    X = quote.copy()
    for m in STUFE4:
        X[m] = standardisiere(paare[f"{variante}_{m}"]) if paare[f"{variante}_{m}"].std() > 0 else 0
    vorhersagen[("4 LLM", variante)] = kreuzvalidierung(X, y, folds)
    zeiten[("4 LLM", variante)] = kaempfer[f"{variante}_llm_sekunden"].mean()

    for stufe in STUFEN:
        zeit = zeiten.get((stufe, variante), zeiten.get(stufe))
        ergebnisse.append({"stufe": stufe, "variante": varianten_name, **bewerte(vorhersagen[(stufe, variante)], y),
                           "sekunden_pro_kaempfer": zeit})
    print("fertig:", varianten_name, flush=True)

methoden = pd.DataFrame(ergebnisse)
methoden.to_csv(ERGEBNISSE / "methodenvergleich.csv", index=False)


# ---------- Differenzen mit Bootstrap-Intervall ----------
def differenz(p1, p2, wiederholungen=1000):
    # Log-Loss von p1 minus Log-Loss von p2 (negativ = p1 besser). p = Mittel über die 10 Wiederholungen.
    # Bootstrap: Kämpfe mit Zurücklegen ziehen und die Differenz neu ausrechnen.
    rng = np.random.default_rng(42)
    werte = []
    for _ in range(wiederholungen):
        i = rng.integers(0, len(y), len(y))
        werte.append(log_loss(y[i], p1[i], labels=[0, 1]) - log_loss(y[i], p2[i], labels=[0, 1]))
    werte = np.array(werte)
    p_boot = min(1.0, 2 * min((werte <= 0).mean(), (werte >= 0).mean()))  # zweiseitiger Bootstrap-p-Wert
    return log_loss(y, p1) - log_loss(y, p2), np.percentile(werte, 2.5), np.percentile(werte, 97.5), p_boot


mittel = {schluessel: v.mean(axis=0) for schluessel, v in vorhersagen.items()}
vergleiche = []
for variante, (varianten_name, _) in VARIANTEN.items():
    for stufe in STUFEN[1:]:
        d, unten, oben, p = differenz(mittel[(stufe, variante)], mittel[("0 Quote", variante)])
        vergleiche.append({"vergleich": f"Stufe {stufe} vs. 0 Quote", "frage": "Sprache über die Quote hinaus",
                           "variante": varianten_name, "diff_log_loss": d, "ki_unten": unten, "ki_oben": oben, "p": p})
    d, unten, oben, p = differenz(mittel[("4 LLM", variante)], mittel[("1 Wortlisten", variante)])
    vergleiche.append({"vergleich": "Stufe 4 LLM vs. 1 Wortlisten", "frage": "H8", "variante": varianten_name,
                       "diff_log_loss": d, "ki_unten": unten, "ki_oben": oben, "p": p})
for stufe in STUFEN[1:]:
    d, unten, oben, p = differenz(mittel[(stufe, "antwort")], mittel[(stufe, "interview")])
    vergleiche.append({"vergleich": f"erste Antwort vs. ganzes Interview ({stufe})", "frage": "H3",
                       "variante": "beide", "diff_log_loss": d, "ki_unten": unten, "ki_oben": oben, "p": p})
vergleiche = pd.DataFrame(vergleiche)
vergleiche["signifikant"] = (vergleiche.ki_oben < 0) | (vergleiche.ki_unten > 0)
# Richtung lesbar machen: negativer Log-Loss-Unterschied = die erste Methode ist besser.
# Bei H3 heißt "besser": die erste Antwort sagt mehr vorher als das ganze Interview.
vergleiche["richtung"] = np.select([vergleiche.ki_oben < 0, vergleiche.ki_unten > 0],
                                   ["signifikant besser", "signifikant schlechter"], "kein Unterschied")
vergleiche.to_csv(ERGEBNISSE / "vergleiche.csv", index=False)

# ---------- H3 in die konfirmatorische Familie, Benjamini-Hochberg neu ----------
# H3 ist laut Projektauftrag (01_projektauftrag/README.md) konfirmatorisch. Getestet mit Stufe 1 (dieselben Wortlisten wie H1/H2):
# Sagt die erste Antwort den Sieg besser vorher als das ganze Interview? Die übrigen Stufen sind explorativ.
from statsmodels.stats.multitest import multipletests

hypothesen = pd.read_csv(ERGEBNISSE / "hypothesen.csv")
hypothesen = hypothesen[hypothesen.hypothese != "H3"]
h3 = vergleiche[vergleiche.frage == "H3"].assign(
    hypothese="H3", merkmal=lambda d: d.vergleich.str.extract(r"\((.+)\)")[0], variante="erste Antwort vs. ganzes Interview",
    zielgroesse="Sieg (Log-Loss-Differenz)", erwartet="-", konfirmatorisch=lambda d: d.merkmal == "1 Wortlisten",
    b=lambda d: d.diff_log_loss, kaempfe=len(y))
hypothesen = pd.concat([hypothesen, h3[["hypothese", "merkmal", "variante", "zielgroesse", "erwartet", "konfirmatorisch",
                                        "b", "ki_unten", "ki_oben", "p", "kaempfe"]]], ignore_index=True)
konf = hypothesen.konfirmatorisch.astype(bool)
hypothesen["q"] = np.nan
hypothesen.loc[konf, "q"] = multipletests(hypothesen.loc[konf, "p"], method="fdr_bh")[1]
hypothesen.to_csv(ERGEBNISSE / "hypothesen.csv", index=False)
print("Konfirmatorisch nach Benjamini-Hochberg (inkl. H3):")
print(hypothesen[konf][["hypothese", "merkmal", "variante", "b", "p", "q"]].round(3).to_string(index=False))

# ---------- Vorhersagen pro Kampf für die Fehleranalyse ----------
tabelle = pd.DataFrame({"fight_id": paare.index, "kaempfer_a": paare.kaempfer_a.values,
                        "kaempfer_b": paare.kaempfer_b.values, "a_gewinnt": y,
                        "p_quote_a": rot.p_quote.values})
for (stufe, variante), p in mittel.items():
    tabelle[f"{stufe} | {variante}"] = p
tabelle.to_csv(ERGEBNISSE / "vorhersagen.csv", index=False)

print()
print(methoden.round(3).to_string(index=False))
print()
print(vergleiche.round(4).to_string(index=False))
