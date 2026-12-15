# Gemeinsame Bausteine für alle Analyse-Skripte: Daten laden und das Paardesign.
#
# PAARDESIGN: Pro Kampf haben wir beide Kämpfer. Wir machen daraus EINE Zeile pro Kampf:
#   Kämpfer A = rote Ecke, Kämpfer B = blaue Ecke
#   y         = 1, wenn A gewinnt
#   quote     = Logit der Siegwahrscheinlichkeit von A laut Wettquote, log(p / (1 - p))
#   merkmal   = Merkmal von A minus Merkmal von B
# Das Modell hat keinen Achsenabschnitt. Dann ist es egal, wer A und wer B ist: Tauscht man die Ecken,
# drehen sich alle Vorzeichen um, und die Vorhersage bleibt dieselbe. Event, Gewichtsklasse und
# Interviewstil sind für beide gleich und fallen durch die Differenz heraus.

from pathlib import Path

import numpy as np
import pandas as pd

HIER = Path(__file__).parent
ERGEBNISSE = HIER / "ergebnisse"
ERGEBNISSE.mkdir(exist_ok=True)
DATEN = HIER / "../02_datenbereitstellung/data/analyse"


def lade_kaempfer():
    # eine Zeile pro Kämpfer: Analysetabelle + Merkmale aus 01_merkmale.py, nur Kämpfe mit Sieger
    tabelle = pd.read_csv(DATEN / "analysetabelle.csv")
    tabelle = tabelle[tabelle.wertbar].copy()
    merkmale = pd.read_csv(ERGEBNISSE / "merkmale.csv")
    return tabelle.merge(merkmale, on="fall")


def logit(p):
    return np.log(p / (1 - p))


def mache_paare(kaempfer, spalten):
    # aus zwei Zeilen pro Kampf (Ecke R und B) eine Zeile pro Kampf machen
    rot = kaempfer[kaempfer.ecke == "R"].set_index("fight_id")
    blau = kaempfer[kaempfer.ecke == "B"].set_index("fight_id")
    rot, blau = rot.align(blau, join="inner", axis=0)
    paare = pd.DataFrame(index=rot.index)
    paare["y"] = rot.sieg.astype(int)
    paare["quote"] = logit(rot.p_quote)
    paare["kaempfer_a"] = rot.kaempfer
    paare["kaempfer_b"] = blau.kaempfer
    for spalte in spalten:
        paare[spalte] = rot[spalte] - blau[spalte]
    return paare


def kreuzvalidierung(X, y, folds, mit_text=None):
    # Gibt für jede Wiederholung die Vorhersagen zurück, die "außerhalb" entstanden sind: jeder Kampf wird
    # von einem Modell vorhergesagt, das ihn beim Training nicht gesehen hat.
    #   X        Merkmale pro Kampf (Spalte "quote" + Sprachmerkmale), als DataFrame
    #   folds    Liste von Wiederholungen, jede eine Liste von (train_index, test_index)
    #   mit_text optional: Funktion(train_index, test_index) -> (X_train, X_test) für TF-IDF, das nur auf
    #            den Trainingstexten gelernt werden darf
    # Modell: logistische Regression ohne Achsenabschnitt mit L2-Regularisierung. Die Stärke C wird in jedem
    # Fold per innerer Kreuzvalidierung gewählt. Die Quote wird mal 10 genommen, damit die Regularisierung
    # sie kaum schrumpft: Sie ist die Basis, nur die Sprachmerkmale sollen gebremst werden.
    from scipy import sparse
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV

    alle = []
    for wiederholung in folds:
        vorhersage = np.zeros(len(y))
        for train, test in wiederholung:
            if mit_text is None:
                X_train, X_test = X.iloc[train].values, X.iloc[test].values
            else:
                X_train, X_test = mit_text(train, test)
            if X_train.shape[1] == 1:
                modell = LogisticRegression(fit_intercept=False, C=1e6)  # nur die Quote: nichts zu regularisieren
            else:
                modell = GridSearchCV(LogisticRegression(fit_intercept=False, max_iter=2000),
                                      {"C": [0.001, 0.01, 0.1, 1, 10]}, scoring="neg_log_loss", cv=5)
            modell.fit(X_train, y[train])
            vorhersage[test] = modell.predict_proba(X_test)[:, 1]
        alle.append(vorhersage)
    return np.array(alle)  # Form: Wiederholungen x Kämpfe


def bewerte(vorhersagen, y):
    # Log-Loss (kleiner ist besser), AUC und Trefferquote, gemittelt über die Wiederholungen
    from sklearn.metrics import log_loss, roc_auc_score
    return {
        "log_loss": np.mean([log_loss(y, v) for v in vorhersagen]),
        "auc": np.mean([roc_auc_score(y, v) for v in vorhersagen]),
        "treffer_%": 100 * np.mean([((v > 0.5) == y).mean() for v in vorhersagen]),
    }


def standardisiere(spalte):
    # durch die Standardabweichung teilen (nicht zentrieren, sonst wäre das Modell nicht mehr symmetrisch).
    # Ein Koeffizient heißt dann: Effekt, wenn A um eine Standardabweichung "mehr" hat als B.
    return spalte / spalte.std()
