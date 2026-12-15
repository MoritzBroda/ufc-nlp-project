# Schritt 1 (Stufe 1 der Methodenleiter): Sprachmerkmale aus Wortlisten
#
# Für jeden Kämpfer und beide Textvarianten (erste Antwort, ganzes Interview) zählen wir, wie oft Wörter aus
# unseren Wortlisten vorkommen, umgerechnet auf "pro 100 Wörter". Dazu VADER (Stimmung) und NRC (Emotionen).
# Das sind die Messgrößen für H1 (Gewissheit), H2 (Einschränkungen), H5 (Fokus auf den Gegner) und H7 (Emotion).
#
# Start (aus dem Repo-Hauptordner):  python 03_analyse/01_merkmale.py      (ca. 2 Minuten)
# Liest:     02_datenbereitstellung/data/analyse/analysetabelle.csv
# Schreibt:  03_analyse/ergebnisse/merkmale.csv            eine Zeile pro Kämpfer
#            03_analyse/ergebnisse/lexika.json             die Wortlisten (für die Web-App)
#            03_analyse/ergebnisse/lexikon_haeufigkeit.csv welches Wort wie oft getroffen hat
#            03_analyse/ergebnisse/lexikon_stichprobe.csv  20 Treffer pro Wortliste zum Prüfen von Hand
#            03_analyse/ergebnisse/zeit_stufe1.json        Rechenzeit pro Kämpfer

import json
import random
import time
from pathlib import Path

import nrclex
import pandas as pd
import spacy
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

HIER = Path(__file__).parent
ERGEBNISSE = HIER / "ergebnisse"
ERGEBNISSE.mkdir(exist_ok=True)

tabelle = pd.read_csv(HIER / "../02_datenbereitstellung/data/analyse/analysetabelle.csv")

# ---------- Wortlisten ----------
# Mehrwortausdrücke ("for sure") werden als Wortfolge gesucht, einzelne Wörter auch in ihrer Grundform (Lemma),
# also trifft "guarantee" auch "guaranteed". Wörter direkt nach "not"/"n't"/"never"/"no" zählen nicht ("not sure").
WORTLISTEN = {
    # H1: Gewissheit, Bestimmtheit
    "gewissheit": [
        "definitely", "absolutely", "certainly", "surely", "sure", "for sure", "no doubt", "without a doubt",
        "guarantee", "100 percent", "a hundred percent", "100%", "confident", "confidence", "ready", "i know",
        "of course", "clearly", "obviously", "easy", "easily", "dominate", "nothing can stop", "inevitable",
        "no question", "trust me", "promise", "believe me", "i'm the best", "better everywhere",
    ],
    # H2: Einschränkungen (Hedges), Unsicherheit
    "hedges": [
        "hopefully", "maybe", "perhaps", "probably", "possibly", "i think", "i guess", "i feel like", "i believe",
        "we'll see", "we will see", "see what happens", "kind of", "sort of", "i hope", "hope", "try", "might",
        "i don't know", "not sure", "i'm not sure", "somewhat", "a little bit", "if everything goes", "fingers crossed",
        "whatever happens", "who knows", "depends",
    ],
    # H1 (Zusatz): Zukunft und Ansage ("I will", "I'm going to")
    "zukunft": ["will", "'ll", "going to", "gonna", "i'm gonna", "i'm going to"],
    # H1 (Zusatz): Finish-Ansagen
    "finish": [
        "knock him out", "knock her out", "knockout", "ko", "tko", "finish", "finish him", "finish her", "submit",
        "submission", "put him away", "put her away", "stop him", "stop her", "break him", "break her", "first round",
    ],
    # H5: über sich selbst
    "ich": ["i", "me", "my", "mine", "myself"],
    # Teamsprache
    "wir": ["we", "us", "our", "ours", "ourselves"],
}
# Version 2 der Wortlisten: Ausdrücke, die bei der Prüfung von Hand (labeln/lexikon_ausdruecke.py) in weniger
# als 5 von 10 Fundstellen wirklich Gewissheit bzw. Unsicherheit ausdrücken, fliegen raus. Die Regel stand vor
# dem Labeln fest, die Prüfung kennt weder Ergebnis noch Quote. Ohne ausgefüllte Datei: Version 1.
PRUEFUNG = HIER / "labeln" / "lexikon_ausdruecke.csv"
LEXIKON_VERSION = 1  # 2 = Prüfung von Jonas, 3 = Jonas und Moritz zusammen (siehe lexikon_praezision.csv)
if PRUEFUNG.exists():
    pruefung = pd.read_csv(PRUEFUNG, sep=None, engine="python", encoding="utf-8-sig", dtype=str).fillna("")
    pruefung["passt"] = pruefung.passt.str.strip().str.lower()
    if (pruefung.passt == "").all():
        print("lexikon_ausdruecke.csv noch nicht gelabelt: Wortlisten Version 1")
    elif (pruefung.passt == "").any():
        raise SystemExit(f"{PRUEFUNG}: Spalte 'passt' ist noch nicht überall gefüllt (ja/nein).")
if PRUEFUNG.exists() and (pruefung.passt != "").all():
    # Version 3: Hat eine zweite Person dieselben Fundstellen blind gelabelt (labeln/lexikon.html ->
    # labels_lexikon_<name>.json), zählen beide Urteile. Dieselbe Regel, nur über alle Urteile:
    # Ein Ausdruck bleibt, wenn mindestens die Hälfte "ja" ist (bei zwei Personen: 10 von 20).
    # Grund: Jonas allein und Moritz allein kamen bei 14 von 20 Ausdrücken zu anderen Entscheidungen
    # (Kappa 0,21, ergebnisse/lexikon_kappa.json), eine Person allein ist zu unsicher.
    urteile = [pruefung[["wortliste", "ausdruck", "passt"]].assign(person="Jonas")]
    for datei in sorted((HIER / "labeln").glob("labels_lexikon_*.json")):
        weitere = json.loads(datei.read_text(encoding="utf-8"))
        urteile.append(pruefung[["wortliste", "ausdruck"]].assign(
            passt=[weitere.get(str(i), "") for i in pruefung.index], person=datei.stem.replace("labels_lexikon_", "")))
    urteile = pd.concat(urteile)
    urteile = urteile[urteile.passt != ""]
    praezision = urteile.assign(ja=urteile.passt.eq("ja")).groupby(["wortliste", "ausdruck"]).ja.agg(["sum", "size"])
    praezision["behalten"] = praezision["sum"] * 2 >= praezision["size"]  # mindestens die Hälfte
    praezision.reset_index().to_csv(ERGEBNISSE / "lexikon_praezision.csv", index=False)
    for (liste, ausdruck), zeile in praezision.iterrows():
        if not zeile.behalten:
            WORTLISTEN[liste] = [a for a in WORTLISTEN[liste] if a != ausdruck]
    LEXIKON_VERSION = 3 if urteile.person.nunique() > 1 else 2
    print(f"Wortlisten Version {LEXIKON_VERSION} ({urteile.person.nunique()} Personen), gestrichen:",
          praezision[~praezision.behalten].index.tolist())

# H5: über den Gegner. Pronomen je nach Geschlecht, dazu Vor- und Nachname des Gegners (Gazetteer aus der Tabelle)
GEGNER_PRONOMEN_M = ["he", "him", "his", "himself"]
GEGNER_PRONOMEN_W = ["she", "her", "hers", "herself"]

NRC_EMOTIONEN = ["fear", "joy", "anticipation", "trust", "anger", "sadness", "positive", "negative"]
with open(Path(nrclex.__file__).parent / "data" / "nrc_en.json", encoding="utf-8") as datei:
    nrc = json.load(datei)  # Wort -> Liste von Emotionen

nlp = spacy.load("en_core_web_sm", disable=["ner"])
vader = SentimentIntensityAnalyzer()
VERNEINUNG = {"not", "n't", "never", "no"}


def zerlege_ausdruck(ausdruck):
    # Ausdruck genauso zerlegen wie die Texte, z. B. "i'm gonna" -> ("i", "'m", "gon", "na")
    return tuple(t.text.lower() for t in nlp.tokenizer(ausdruck))


def zaehle(woerter, lemmas, ausdruecke):
    # Sucht alle Ausdrücke einer Wortliste. Gibt die Trefferstellen (Position, Ausdruck) zurück.
    # Lange Ausdrücke zuerst, und jedes Wort zählt nur einmal: "for sure" ist ein Treffer, nicht zwei.
    treffer = []
    belegt = set()
    for ausdruck in sorted(ausdruecke, key=len, reverse=True):
        n = len(ausdruck)
        for i in range(len(woerter) - n + 1):
            if n == 1:
                gleich = woerter[i] == ausdruck[0] or lemmas[i] == ausdruck[0]
            else:
                gleich = tuple(woerter[i:i + n]) == ausdruck
            stellen = set(range(i, i + n))
            if gleich and not stellen & belegt and not (i > 0 and woerter[i - 1] in VERNEINUNG):
                treffer.append((i, " ".join(ausdruck)))
                belegt |= stellen
    return treffer


def merkmale(text, gegner, frauenkampf):
    doc = nlp(text)
    tokens = [t for t in doc if not t.is_punct and not t.is_space]
    woerter = [t.text.lower() for t in tokens]
    lemmas = [t.lemma_.lower() for t in tokens]
    anzahl = max(len(woerter), 1)
    pro_100 = lambda zahl: 100 * zahl / anzahl

    ergebnis = {"woerter": len(woerter)}
    alle_treffer = {}
    for name, liste in WORTLISTEN.items():
        alle_treffer[name] = zaehle(woerter, lemmas, [zerlege_ausdruck(a) for a in liste])
    # Gegner: Pronomen plus Name (jeder Namensteil mit mehr als 2 Buchstaben)
    gegner_liste = (GEGNER_PRONOMEN_W if frauenkampf else GEGNER_PRONOMEN_M) + [
        teil.lower() for teil in gegner.split() if len(teil) > 2]
    alle_treffer["gegner"] = zaehle(woerter, lemmas, [zerlege_ausdruck(a) for a in gegner_liste])

    for name, treffer in alle_treffer.items():
        ergebnis[name] = pro_100(len(treffer))
    # Anteil Gegner an "Ich + Gegner": 0 = nur über sich, 1 = nur über den Gegner
    ich, geg = len(alle_treffer["ich"]), len(alle_treffer["gegner"])
    ergebnis["gegner_anteil"] = geg / (ich + geg) if ich + geg > 0 else 0.5

    # VADER: Mittelwert des compound-Werts über alle Sätze (-1 negativ bis +1 positiv)
    saetze = [s.text for s in doc.sents if s.text.strip()]
    ergebnis["vader"] = sum(vader.polarity_scores(s)["compound"] for s in saetze) / max(len(saetze), 1)

    # NRC: Anteil Wörter pro Emotion (über die Grundform)
    for emotion in NRC_EMOTIONEN:
        ergebnis["nrc_" + emotion] = pro_100(sum(1 for l in lemmas if emotion in nrc.get(l, [])))

    # Trefferstellen mit Kontext für die Prüfung von Hand
    kontext = {name: [(" ".join(woerter[max(0, i - 8):i + 9]), wort) for i, wort in treffer]
               for name, treffer in alle_treffer.items()}
    return ergebnis, kontext


start_zeit = time.time()
zeilen = []
haeufigkeit = {}
stichprobe_kandidaten = {}
for nummer, zeile in enumerate(tabelle.itertuples(), start=1):
    frauenkampf = str(zeile.gewichtsklasse).startswith("Women")
    neu = {"fall": zeile.fall}
    for variante, text in [("antwort", zeile.text_erste_antwort), ("interview", zeile.text_interview)]:
        werte, kontext = merkmale(str(text), zeile.gegner, frauenkampf)
        for name, wert in werte.items():
            neu[f"{variante}_{name}"] = wert
        if variante == "interview":
            for name, treffer in kontext.items():
                for satz, wort in treffer:
                    haeufigkeit[(name, wort)] = haeufigkeit.get((name, wort), 0) + 1
                    stichprobe_kandidaten.setdefault(name, []).append((zeile.fall, zeile.kaempfer, wort, satz))
    zeilen.append(neu)
    if nummer % 50 == 0:
        print(nummer, "von", len(tabelle), flush=True)

merkmal_tabelle = pd.DataFrame(zeilen)
# Rechenzeit pro Kämpfer (beide Textvarianten) für die Kosten-Spalte im Methodenvergleich
with open(ERGEBNISSE / "zeit_stufe1.json", "w") as datei:
    json.dump({"sekunden_pro_kaempfer": (time.time() - start_zeit) / len(tabelle)}, datei)
merkmal_tabelle.to_csv(ERGEBNISSE / "merkmale.csv", index=False)

pd.DataFrame([{"wortliste": n, "ausdruck": w, "treffer": z} for (n, w), z in haeufigkeit.items()]) \
    .sort_values(["wortliste", "treffer"], ascending=[True, False]) \
    .to_csv(ERGEBNISSE / "lexikon_haeufigkeit.csv", index=False)

# 20 zufällige Treffer pro Wortliste: Spalte "korrekt" von Hand mit ja/nein füllen
random.seed(42)
stichprobe = []
for name, kandidaten in stichprobe_kandidaten.items():
    for fall, kaempfer, wort, satz in random.sample(kandidaten, min(20, len(kandidaten))):
        stichprobe.append({"wortliste": name, "fall": fall, "kaempfer": kaempfer, "treffer": wort,
                           "kontext": satz, "korrekt": ""})
# nicht überschreiben, wenn die Spalte "korrekt" schon von Hand gefüllt ist
alte = ERGEBNISSE / "lexikon_stichprobe.csv"
if alte.exists() and pd.read_csv(alte).korrekt.notna().any():
    print("lexikon_stichprobe.csv ist schon gelabelt und bleibt unverändert")
else:
    pd.DataFrame(stichprobe).to_csv(alte, index=False)

with open(ERGEBNISSE / "lexika.json", "w", encoding="utf-8") as datei:
    json.dump({**WORTLISTEN, "gegner": GEGNER_PRONOMEN_M + GEGNER_PRONOMEN_W + ["<Vor- und Nachname des Gegners>"],
               "nrc": NRC_EMOTIONEN}, datei, ensure_ascii=False, indent=1)

print()
print("Mittelwerte pro 100 Wörter (ganzes Interview):")
print(merkmal_tabelle.filter(like="interview_").mean().round(2).to_string())
