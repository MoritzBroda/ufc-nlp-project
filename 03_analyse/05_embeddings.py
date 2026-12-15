# Schritt 4b (Stufe 3 der Methodenleiter): Embeddings, also Bedeutung statt einzelner Wörter
#
# Jeder Text wird mit dem Embedding-Modell nomic-embed-text (über Ollama) in einen Vektor mit 768 Zahlen
# übersetzt. Ähnliche Aussagen bekommen ähnliche Vektoren, auch wenn andere Wörter benutzt werden.
# Lange Interviews werden in Stücke von 250 Wörtern zerlegt (das Modell liest nicht beliebig viel auf einmal),
# jedes Stück bekommt einen Vektor, und wir nehmen den Mittelwert.
# nomic-embed-text erwartet vor dem Text ein Präfix für die Aufgabe, hier "classification: ".
#
# Vorher:  ollama pull nomic-embed-text
# Start (aus dem Repo-Hauptordner):  python 03_analyse/05_embeddings.py      (wenige Minuten)
# Schreibt:  ergebnisse/embeddings_antwort.npy, ergebnisse/embeddings_interview.npy   (eine Zeile pro Kämpfer)
#            ergebnisse/embeddings_faelle.json   welche Zeile zu welchem Kämpfer gehört
#            ergebnisse/zeit_stufe3.json         Rechenzeit pro Kämpfer

import json
import time

import numpy as np
import ollama
import pandas as pd

from gemeinsam import DATEN, ERGEBNISSE

STUECK = 250  # Wörter pro Stück

tabelle = pd.read_csv(DATEN / "analysetabelle.csv")
tabelle = tabelle[tabelle.wertbar]


def embedding(text):
    woerter = str(text).split()
    stuecke = [" ".join(woerter[i:i + STUECK]) for i in range(0, max(len(woerter), 1), STUECK)]
    antwort = ollama.embed(model="nomic-embed-text", input=["classification: " + s for s in stuecke])
    return np.mean(antwort.embeddings, axis=0)


start_zeit = time.time()
for variante, spalte in [("antwort", "text_erste_antwort"), ("interview", "text_interview")]:
    vektoren = []
    for nummer, text in enumerate(tabelle[spalte], start=1):
        vektoren.append(embedding(text))
        if nummer % 100 == 0:
            print(variante, nummer, "von", len(tabelle), flush=True)
    np.save(ERGEBNISSE / f"embeddings_{variante}.npy", np.array(vektoren))

with open(ERGEBNISSE / "embeddings_faelle.json", "w") as datei:
    json.dump(list(tabelle.fall), datei)
with open(ERGEBNISSE / "zeit_stufe3.json", "w") as datei:
    json.dump({"sekunden_pro_kaempfer": (time.time() - start_zeit) / len(tabelle)}, datei)
print("fertig:", len(tabelle), "Kämpfer,", f"{(time.time() - start_zeit) / len(tabelle):.2f} s pro Kämpfer")
