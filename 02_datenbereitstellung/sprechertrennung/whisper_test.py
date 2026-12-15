# Whisper-Test: Wie gut trennt WhisperX (Whisper + pyannote) Reporter und Kämpfer?
# Vergleicht die automatische Sprechertrennung mit unseren Labels aus ../annotation/label-tool/daten/.
# Ergebnisse: siehe 02_datenbereitstellung/README.md
#
# Vorher (einmalig):  pip install -r requirements-audio.txt   (siehe Haupt-README)
#                     Audio der gelabelten Videos nach ../data/audio/ laden:
#                     yt-dlp -f bestaudio -o "../data/audio/%(id)s.%(ext)s" <URL>
# Start (aus diesem Ordner):  python whisper_test.py
#
# Die drei Modelle laufen nacheinander (sonst reichen 8 GB Grafikspeicher nicht) und speichern ihr Ergebnis
# in ../data/audio/zwischenstand/. Beim nächsten Start wird nur noch ausgewertet, das dauert Sekunden.
# Neu rechnen: den Ordner zwischenstand löschen.

import gc
import glob
import json
import os
import time

import pandas as pd
import torch
import whisperx
from sklearn.metrics import cohen_kappa_score
from whisperx.diarize import DiarizationPipeline

GERAET = "cuda"  # ohne NVIDIA-GPU: "cpu" (deutlich langsamer)
ORDNER = "../data/audio/zwischenstand"
os.makedirs(ORDNER, exist_ok=True)

# Ground Truth: Moritz hat alle 10 Videos gelabelt, Jonas 6 davon
with open("../annotation/label-tool/daten/segmente_MO.json", encoding="utf-8") as datei:
    videos = json.load(datei)["videos"]


def lade_audio(video_id):
    return whisperx.load_audio(glob.glob(f"../data/audio/{video_id}.*")[0])


def gib_grafikspeicher_frei():
    gc.collect()
    torch.cuda.empty_cache()


# ---------- Schritt 1: Whisper schreibt den Text mit (Zeitstempel pro Segment) ----------
fehlt = [v for v in videos if not os.path.exists(f"{ORDNER}/{v['id']}_text.json")]
if fehlt:
    start_zeit = time.time()
    whisper = whisperx.load_model("large-v3", GERAET, compute_type="float16", language="en")
    for video in fehlt:
        transkript = whisper.transcribe(lade_audio(video["id"]), batch_size=8)
        with open(f"{ORDNER}/{video['id']}_text.json", "w", encoding="utf-8") as datei:
            json.dump(transkript, datei, ensure_ascii=False)
        print("Whisper fertig:", video["id"], flush=True)
    del whisper
    gib_grafikspeicher_frei()
    print(f"Schritt 1 (Whisper): {time.time() - start_zeit:.0f} Sekunden", flush=True)

# ---------- Schritt 2: Zeitstempel pro Wort ----------
fehlt = [v for v in videos if not os.path.exists(f"{ORDNER}/{v['id']}_woerter.json")]
if fehlt:
    start_zeit = time.time()
    wortzeiten, wortzeiten_info = whisperx.load_align_model(language_code="en", device=GERAET)
    for video in fehlt:
        with open(f"{ORDNER}/{video['id']}_text.json", encoding="utf-8") as datei:
            transkript = json.load(datei)
        transkript = whisperx.align(transkript["segments"], wortzeiten, wortzeiten_info, lade_audio(video["id"]), GERAET)
        with open(f"{ORDNER}/{video['id']}_woerter.json", "w", encoding="utf-8") as datei:
            json.dump(transkript, datei, ensure_ascii=False)
        print("Wortzeiten fertig:", video["id"], flush=True)
    del wortzeiten
    gib_grafikspeicher_frei()
    print(f"Schritt 2 (Wortzeiten): {time.time() - start_zeit:.0f} Sekunden", flush=True)

# ---------- Schritt 3: pyannote erkennt, wer wann redet (ohne Text) ----------
fehlt = [v for v in videos if not os.path.exists(f"{ORDNER}/{v['id']}_sprecher.csv")]
if fehlt:
    start_zeit = time.time()
    sprechertrennung = DiarizationPipeline(device=GERAET)  # nutzt den Hugging-Face-Token aus dem Cache bzw. HF_TOKEN
    for video in fehlt:
        sprecher = sprechertrennung(lade_audio(video["id"]))
        sprecher[["start", "end", "speaker"]].to_csv(f"{ORDNER}/{video['id']}_sprecher.csv", index=False)
        print("pyannote fertig:", video["id"], flush=True)
    del sprechertrennung
    gib_grafikspeicher_frei()
    print(f"Schritt 3 (pyannote): {time.time() - start_zeit:.0f} Sekunden", flush=True)


# ---------- Schritt 4: Auswertung gegen unsere Labels ----------
def label_pro_zehntelsekunde(abschnitte, anzahl_schritte):
    # wie im Notebook uebereinstimmung.ipynb: jeder 0,1-Sekunden-Schritt bekommt ein Label
    labels = ["stille"] * anzahl_schritte
    for start, ende, sprecher in abschnitte:
        for i in range(round(start * 10), min(round(ende * 10), anzahl_schritte)):
            labels[i] = sprecher
    return labels


def finde_rollen(sprecher, anzahl_kaempfer):
    # Ohne Labels: Die Kämpfer reden am meisten. Die n Sprecher mit der meisten Redezeit sind die Kämpfer.
    # Wer davon im Mittel früher redet, ist f1 (der Median ignoriert einzelne falsch zugeordnete Schnipsel).
    # Alle anderen sind Reporter (wir labeln mehrere Reporter auch nur als "reporter").
    sprecher = sprecher.assign(dauer=sprecher.end - sprecher.start)
    redezeit = sprecher.groupby("speaker")["dauer"].sum().sort_values(ascending=False)
    kaempfer = redezeit.index[:anzahl_kaempfer]
    mittlere_zeit = sprecher.groupby("speaker")["start"].median()[kaempfer].sort_values()
    rollen = {name: "reporter" for name in redezeit.index}
    for nummer, name in enumerate(mittlere_zeit.index, start=1):
        rollen[name] = f"f{nummer}"
    return rollen


ergebnisse = []
alle = {"wahr": [], "pyannote": [], "whisper": []}
transkripte = {}

for video in videos:
    with open(f"{ORDNER}/{video['id']}_woerter.json", encoding="utf-8") as datei:
        transkript = json.load(datei)
    sprecher = pd.read_csv(f"{ORDNER}/{video['id']}_sprecher.csv")

    # jedes Wort bekommt seinen Sprecher, dann SPEAKER_00, SPEAKER_01, ... in reporter / f1 / f2 übersetzen
    transkript = whisperx.assign_word_speakers(sprecher, transkript)
    rollen = finde_rollen(sprecher, len(video["fighters"]))

    # aufeinanderfolgende Wörter derselben Rolle zu einem Redebeitrag zusammenfassen
    beitraege = []
    for segment in transkript["segments"]:
        for wort in segment["words"]:
            if "start" not in wort or "speaker" not in wort:
                continue  # manche Wörter (z. B. Zahlen) haben keinen Zeitstempel
            rolle = rollen[wort["speaker"]]
            if beitraege and beitraege[-1]["rolle"] == rolle:
                beitraege[-1]["ende"] = wort["end"]
                beitraege[-1]["text"] += " " + wort["word"]
            else:
                beitraege.append({"start": wort["start"], "ende": wort["end"], "rolle": rolle, "text": wort["word"]})

    anzahl_schritte = int(video["duration"] * 10)
    wahr = label_pro_zehntelsekunde([(s["s"], s["e"], s["sp"]) for s in video["segments"]], anzahl_schritte)
    pyannote_labels = label_pro_zehntelsekunde(
        [(s, e, rollen[name]) for s, e, name in zip(sprecher.start, sprecher.end, sprecher.speaker)], anzahl_schritte)
    whisper_labels = label_pro_zehntelsekunde([(b["start"], b["ende"], b["rolle"]) for b in beitraege], anzahl_schritte)

    ergebnisse.append({
        "video": video["id"],
        "minuten": round(anzahl_schritte / 600, 1),
        "sprecher_erkannt": len(rollen),
        "pyannote_%": round(100 * sum(a == b for a, b in zip(wahr, pyannote_labels)) / anzahl_schritte, 1),
        "pyannote_kappa": round(cohen_kappa_score(wahr, pyannote_labels), 2),
        "whisper_%": round(100 * sum(a == b for a, b in zip(wahr, whisper_labels)) / anzahl_schritte, 1),
        "whisper_kappa": round(cohen_kappa_score(wahr, whisper_labels), 2),
    })

    alle["wahr"] += wahr
    alle["pyannote"] += pyannote_labels
    alle["whisper"] += whisper_labels
    transkripte[video["id"]] = beitraege

print()
print(pd.DataFrame(ergebnisse).to_string(index=False))
for methode in ["pyannote", "whisper"]:
    prozent = 100 * sum(a == b for a, b in zip(alle["wahr"], alle[methode])) / len(alle["wahr"])
    print(f"{methode} gesamt: {prozent:.1f} % gleich, Kappa {cohen_kappa_score(alle['wahr'], alle[methode]):.2f}")

# Wo liegt die Automatik daneben? Zeilen: wahr, Spalten: Whisper, Werte: Sekunden
print()
print(pd.crosstab(pd.Series(alle["wahr"], name="wahr"), pd.Series(alle["whisper"], name="whisper")) / 10)

# Redebeiträge mit Rolle und Text für später aufheben (nicht im Repo, siehe .gitignore)
with open("../data/audio/transkripte_whisper.json", "w", encoding="utf-8") as datei:
    json.dump(transkripte, datei, ensure_ascii=False, indent=1)
