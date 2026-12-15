# Schritt 4a (Stufe 4 der Methodenleiter): LLM bewertet Zuversicht und Gemütslage, zero-shot
#
# Lokales LLM über Ollama (qwen3.5:9b), temperature 0, Thinking aus. Die Antwort muss ein festes JSON-Schema
# erfüllen (Enum mit der Option "unclear"). Das Codebuch im Prompt ist dasselbe wie im Label-Tool (labeln/).
#   Lauf 1: alle Kämpfer, erste Antwort und ganzes Interview
#   Lauf 2 und 3: nur die 50 Antworten der Label-Stichprobe, um zu prüfen, ob das LLM immer gleich antwortet
# Jede Antwort wird sofort in ergebnisse/llm_roh.jsonl gespeichert. Bricht das Skript ab, macht es beim
# nächsten Start dort weiter.
#
# Vorher: Ollama installieren und  ollama pull qwen3.5:9b
# Start (aus dem Repo-Hauptordner):  python 03_analyse/04_llm.py      (ca. 1 Stunde auf einer RTX 2080 Super)
# Schreibt:  ergebnisse/llm_roh.jsonl   jede einzelne LLM-Antwort mit Zeit
#            ergebnisse/llm.csv         eine Zeile pro Kämpfer (Lauf 1), Zuversicht als Zahl

import json
import time

import ollama
import pandas as pd

from gemeinsam import DATEN, ERGEBNISSE, HIER

MODELL = "qwen3.5:9b"
ROH = ERGEBNISSE / "llm_roh.jsonl"

ANWEISUNG = """You read what a UFC fighter said in a media interview a few days before a fight.
Rate how CONFIDENT the fighter sounds about the upcoming fight and himself or herself.
Do not guess who wins. Rate only the tone of what is said.

confidence:
- high: assertive, no qualifications, predicts a win or finish ("I'm ready", "definitely", "I'm gonna knock him out")
- medium: positive but reserved or matter-of-fact ("feeling good, camp went well"), no clear prediction
- low: many qualifications, doubts, worries, injuries ("hopefully", "we'll see", "I don't know")
- unclear: text too short, transcript broken, not about the fight, or irony you cannot interpret

mood:
- tense: nervous, anxious, irritated, under pressure
- relaxed: calm, joking, loose, enjoying it
- neutral: neither
- unclear: cannot tell

Give a one-sentence reason first, then the labels."""

SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high", "unclear"]},
        "mood": {"type": "string", "enum": ["tense", "relaxed", "neutral", "unclear"]},
    },
    "required": ["reason", "confidence", "mood"],
}


def frage_llm(text):
    start = time.time()
    antwort = ollama.chat(
        model=MODELL,
        messages=[{"role": "system", "content": ANWEISUNG}, {"role": "user", "content": text}],
        format=SCHEMA,
        think=False,
        options={"temperature": 0, "seed": 1, "num_ctx": 8192},
    )
    inhalt = antwort.message.content
    try:
        ergebnis = json.loads(inhalt)
        schema_ok = ergebnis.get("confidence") in SCHEMA["properties"]["confidence"]["enum"]
    except json.JSONDecodeError:
        ergebnis, schema_ok = {}, False
    return {**ergebnis, "schema_ok": schema_ok, "sekunden": round(time.time() - start, 2), "roh": inhalt}


# schon erledigte Aufrufe laden (falls das Skript vorher abgebrochen ist)
erledigt = set()
if ROH.exists():
    for zeile in ROH.read_text(encoding="utf-8").splitlines():
        eintrag = json.loads(zeile)
        erledigt.add((eintrag["lauf"], eintrag["fall"], eintrag["variante"]))

tabelle = pd.read_csv(DATEN / "analysetabelle.csv")
tabelle = tabelle[tabelle.wertbar]
stichprobe = [e["fall"] for e in json.loads((HIER / "labeln/stichprobe.json").read_text(encoding="utf-8"))]

aufgaben = []
for zeile in tabelle.itertuples():
    aufgaben.append((1, zeile.fall, "antwort", zeile.text_erste_antwort))
    aufgaben.append((1, zeile.fall, "interview", zeile.text_interview))
for lauf in [2, 3]:
    for zeile in tabelle[tabelle.fall.isin(stichprobe)].itertuples():
        aufgaben.append((lauf, zeile.fall, "antwort", zeile.text_erste_antwort))
aufgaben = [a for a in aufgaben if (a[0], a[1], a[2]) not in erledigt]
print(len(aufgaben), "Aufrufe offen", flush=True)

with open(ROH, "a", encoding="utf-8") as datei:
    for nummer, (lauf, fall, variante, text) in enumerate(aufgaben, start=1):
        ergebnis = frage_llm(str(text))
        datei.write(json.dumps({"lauf": lauf, "fall": fall, "variante": variante, **ergebnis}, ensure_ascii=False) + "\n")
        datei.flush()
        if nummer % 25 == 0:
            print(nummer, "von", len(aufgaben), f"({ergebnis['sekunden']} s pro Aufruf)", flush=True)

# ---------- Zusammenfassen: eine Zeile pro Kämpfer aus Lauf 1 ----------
# Zuversicht als Zahl: low = -1, medium = 0, high = +1, unclear = 0 (zählt wie "keine Aussage")
ZAHL = {"low": -1, "medium": 0, "high": 1, "unclear": 0}
roh = pd.read_json(ROH, lines=True)
lauf1 = roh[roh.lauf == 1]
llm = pd.DataFrame({"fall": tabelle.fall})
for variante in ["antwort", "interview"]:
    teil = lauf1[lauf1.variante == variante].set_index("fall")
    llm[f"{variante}_llm_label"] = llm.fall.map(teil.confidence)
    llm[f"{variante}_llm_zuversicht"] = llm[f"{variante}_llm_label"].map(ZAHL).fillna(0)
    llm[f"{variante}_llm_angespannt"] = (llm.fall.map(teil["mood"]) == "tense").astype(int)
    llm[f"{variante}_llm_locker"] = (llm.fall.map(teil["mood"]) == "relaxed").astype(int)
    llm[f"{variante}_llm_sekunden"] = llm.fall.map(teil.sekunden)
llm.to_csv(ERGEBNISSE / "llm.csv", index=False)

print()
print("Schema eingehalten:", f"{100 * roh.schema_ok.mean():.1f} %")
for variante in ["antwort", "interview"]:
    print(variante, llm[f"{variante}_llm_label"].value_counts().to_dict(),
          f"| {llm[f'{variante}_llm_sekunden'].mean():.1f} s pro Kämpfer")
