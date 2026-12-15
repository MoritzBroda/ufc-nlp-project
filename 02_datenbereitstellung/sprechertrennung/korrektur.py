# Korrektur der geprüften Transkripte (nach pruefliste.py und der Prüfung von Hand)
#
# Fälle mit Urteil neu_zuordnen, start_kuerzen, ende_kuerzen, rolle_tauschen werden neu bearbeitet:
#   1. Ausschnitt neu setzen: "Start h:mm:ss" / "Ende h:mm:ss" aus der Spalte grund, sonst wie im Gesamtlauf
#   2. Audio genau für diesen Bereich neu laden und schneiden, WhisperX + pyannote nur für diese Ausschnitte
#   3. Wer der Kämpfer ist, legst DU fest (sprecherwahl.html lesen, sprecherwahl.csv ausfüllen).
#      Bei diesen Fällen hat die Regel "wer am meisten redet" ja gerade versagt.
#
# Start (aus diesem Ordner, venv aktiv):
#   python korrektur.py --vorbereiten     ~5–10 min GPU, schreibt ../data/audio/korrektur/sprecherwahl.html + .csv
#   -> in sprecherwahl.csv pro Sprecher die Spalte rolle setzen: f1 (Kämpfer) oder reporter
#      (Kämpfer von pyannote in zwei Sprecher aufgeteilt? dann beide f1)
#   python korrektur.py --anwenden        schreibt ../data/audio/transkripte_final.json + korrektur_protokoll.csv
#
# Fälle mit Urteil ausschliessen fallen raus, im Paardesign zusammen mit dem Gegner.

import argparse
import html
import json
import re
import subprocess
import time
from pathlib import Path

import pandas as pd

import transkribieren as tk  # gleiche Ordner, Cookies, Hilfsfunktionen wie im Gesamtlauf

AUDIO = tk.DATEN / "audio"
KORR = AUDIO / "korrektur"
KORR.mkdir(exist_ok=True)
ORDNER = {s: KORR / s for s in ["audio", "text", "woerter", "sprecher"]}
for o in ORDNER.values():
    o.mkdir(exist_ok=True)
NEU_BEARBEITEN = {"neu_zuordnen", "start_kuerzen", "ende_kuerzen", "rolle_tauschen"}


def lade_pruefung():
    datei = AUDIO / "pruefung_transkripte.csv"
    for kodierung in ["utf-8-sig", "cp1252"]:          # Excel speichert unter Windows oft als cp1252 mit ";"
        try:
            p = pd.read_csv(datei, sep=None, engine="python", encoding=kodierung, dtype=str).fillna("")
            break
        except UnicodeDecodeError:
            continue
    p["urteil"] = p.urteil.str.strip().str.lower()
    return p


def zeit(text, wort):
    """'Start 3:48:00' -> 13680 Sekunden. Auch 'Ende 34:24' (mm:ss)."""
    m = re.search(wort + r"\D{0,3}(\d{1,2}):(\d{2})(?::(\d{2}))?", text, re.I)
    if not m:
        return None
    a, b, c = m.groups()
    return int(a) * 3600 + int(b) * 60 + int(c) if c else int(a) * 60 + int(b)


def faelle_zur_korrektur():
    p = lade_pruefung()
    plan = pd.read_csv(tk.LAUF / "plan.csv", dtype={"fight_id": str, "ecke": str}).fillna("")
    k = p[p.urteil.isin(NEU_BEARBEITEN)].merge(plan[["fall", "video_id", "start", "ende"]], on="fall")
    k["start_neu"] = [zeit(g, "start") or s for g, s in zip(k.grund, k.start)]
    k["ende_neu"] = [zeit(g, "ende") or e for g, e in zip(k.grund, k.ende)]
    falsch = k[k.ende_neu <= k.start_neu]
    if len(falsch):
        raise SystemExit(f"Ende vor Start, bitte grund prüfen: {falsch[['fall', 'grund']].values.tolist()}")
    return k


# ---------- Vorbereiten: Audio, WhisperX, pyannote nur für die Korrekturfälle ----------
def lade_audio(k):
    from yt_dlp import YoutubeDL
    for video_id, gruppe in k.groupby("video_id"):
        if all(list(ORDNER["audio"].glob(f"{f}.*")) for f in gruppe.fall):
            continue
        time.sleep(tk.PAUSE_SEK)
        with YoutubeDL(tk.ydl_optionen(format="bestaudio/best", outtmpl=str(tk.VOLL / "%(id)s.%(ext)s"))) as ydl:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
        quelle = Path(ydl.prepare_filename(info))
        for z in gruppe.itertuples():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(z.start_neu), "-to", str(z.ende_neu), "-i", str(quelle),
                            "-vn", "-c", "copy", str(ORDNER["audio"] / f"{z.fall}{quelle.suffix}")], check=True)
        quelle.unlink()
        print("  Audio:", video_id, len(gruppe), "Ausschnitt(e)", flush=True)


def datei(fall):
    return next(p for p in ORDNER["audio"].glob(f"{fall}.*") if not p.name.endswith(".part"))


def gpu(k):
    import whisperx
    from whisperx.diarize import DiarizationPipeline
    faelle = list(k.fall)
    modell = whisperx.load_model("large-v3", tk.GERAET, compute_type="float16", language="en")
    for f in faelle:
        if not (ORDNER["text"] / f"{f}.json").exists():
            erg = modell.transcribe(whisperx.load_audio(str(datei(f))), batch_size=16)
            (ORDNER["text"] / f"{f}.json").write_text(json.dumps(erg, ensure_ascii=False), encoding="utf-8")
    del modell
    tk.gib_grafikspeicher_frei()
    modell, info = whisperx.load_align_model(language_code="en", device=tk.GERAET)
    for f in faelle:
        if not (ORDNER["woerter"] / f"{f}.json").exists():
            text = json.loads((ORDNER["text"] / f"{f}.json").read_text(encoding="utf-8"))
            erg = whisperx.align(text["segments"], modell, info, whisperx.load_audio(str(datei(f))), tk.GERAET)
            (ORDNER["woerter"] / f"{f}.json").write_text(json.dumps(erg, ensure_ascii=False), encoding="utf-8")
    del modell
    tk.gib_grafikspeicher_frei()
    pipeline = DiarizationPipeline(device=tk.GERAET)
    for f in faelle:
        if not (ORDNER["sprecher"] / f"{f}.csv").exists():
            s = pipeline(whisperx.load_audio(str(datei(f))), min_speakers=2)
            s[["start", "end", "speaker"]].to_csv(ORDNER["sprecher"] / f"{f}.csv", index=False)
        print("  fertig:", f, flush=True)
    del pipeline
    tk.gib_grafikspeicher_frei()


def woerter_mit_sprecher(fall):
    import whisperx
    woerter = json.loads((ORDNER["woerter"] / f"{fall}.json").read_text(encoding="utf-8"))
    sprecher = pd.read_csv(ORDNER["sprecher"] / f"{fall}.csv")
    woerter = whisperx.assign_word_speakers(sprecher, woerter)
    return [w for seg in woerter["segments"] for w in seg.get("words", []) if "start" in w and "speaker" in w], sprecher


def sprecherwahl(k):
    # bereits getroffene Wahl (fall, speaker -> rolle) behalten, nur neue Fälle bekommen den Vorschlag
    alt = {}
    if (KORR / "sprecherwahl.csv").exists():
        w = pd.read_csv(KORR / "sprecherwahl.csv", sep=None, engine="python", encoding="utf-8-sig", dtype=str).fillna("")
        alt = {(f, s): r for f, s, r in w[["fall", "speaker", "rolle"]].values}
    zeilen, karten = [], []
    for z in k.itertuples():
        woerter, sprecher = woerter_mit_sprecher(z.fall)
        redezeit = (sprecher.end - sprecher.start).groupby(sprecher.speaker).sum().sort_values(ascending=False)
        abschnitte = ""
        for i, (spk, sek) in enumerate(redezeit.items()):
            text = " ".join(w["word"] for w in woerter if w["speaker"] == spk)
            erster = next((w["start"] for w in woerter if w["speaker"] == spk), 0)
            zeilen.append({"fall": z.fall, "kaempfer": z.kaempfer, "urteil": z.urteil, "speaker": spk,
                           "redezeit_s": round(sek), "rolle": alt.get((z.fall, spk), "f1" if i == 0 else "reporter"),
                           "textanfang": text[:150]})
            link = f"https://www.youtube.com/watch?v={z.video_id}&t={int(z.start_neu + erster)}s"
            abschnitte += (f"<p><b>{spk}</b> · {round(sek)} s · Vorschlag {'f1' if i == 0 else 'reporter'} · "
                           f"<a href='{link}' target='_blank'>Video</a><br>{html.escape(text[:600])}</p>")
        karten.append(f"<section><h2>{html.escape(z.kaempfer)} <small>{z.fall} · {z.urteil} · "
                      f"{int(z.start_neu)}–{int(z.ende_neu)} s</small></h2>{abschnitte}</section>")
    pd.DataFrame(zeilen).to_csv(KORR / "sprecherwahl.csv", index=False, encoding="utf-8-sig", sep=";")
    (KORR / "sprecherwahl.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Sprecherwahl</title><style>body{font-family:system-ui;max-width:1000px;"
        "margin:auto;padding:16px}section{border:1px solid #ccc;border-radius:10px;padding:8px 16px;margin:12px 0}"
        "small{color:#666}p{font-size:14px}</style><h1>Sprecherwahl</h1><p>Pro Fall: welcher SPEAKER ist der Kämpfer? "
        "In sprecherwahl.csv die Spalte <code>rolle</code> anpassen (f1 oder reporter).</p>" + "".join(karten), encoding="utf-8")
    print(f"\nJetzt lesen: {KORR / 'sprecherwahl.html'}\nAusfüllen:   {KORR / 'sprecherwahl.csv'} (Spalte rolle)")


# ---------- Anwenden: Redebeiträge neu bauen, finale Datei schreiben ----------
def anwenden():
    k = faelle_zur_korrektur()
    for kodierung in ["utf-8-sig", "cp1252"]:
        try:
            wahl = pd.read_csv(KORR / "sprecherwahl.csv", sep=None, engine="python", encoding=kodierung, dtype=str).fillna("")
            break
        except UnicodeDecodeError:
            continue
    transkripte = json.loads((AUDIO / "transkripte_gesamt.json").read_text(encoding="utf-8"))
    protokoll = []
    for z in k.itertuples():
        rollen = dict(zip(*wahl[wahl.fall == z.fall][["speaker", "rolle"]].values.T))
        if "f1" not in rollen.values():
            raise SystemExit(f"{z.fall}: in sprecherwahl.csv ist kein Sprecher als f1 markiert")
        woerter, _ = woerter_mit_sprecher(z.fall)
        beitraege = []
        for w in woerter:
            rolle = rollen.get(w["speaker"], "reporter")
            s, e = round(z.start_neu + w["start"], 2), round(z.start_neu + w["end"], 2)
            if beitraege and beitraege[-1]["rolle"] == rolle:
                beitraege[-1]["ende"] = e
                beitraege[-1]["text"] += " " + w["word"]
            else:
                beitraege.append({"start": s, "ende": e, "rolle": rolle, "text": w["word"]})
        alt = transkripte[z.fall]
        woerter_alt = sum(len(b["text"].split()) for b in alt["beitraege"] if b["rolle"] == "f1")
        alt.update(start_sek=float(z.start_neu), ende_sek=float(z.ende_neu), beitraege=beitraege, korrigiert=z.urteil)
        woerter_neu = sum(len(b["text"].split()) for b in beitraege if b["rolle"] == "f1")
        protokoll.append({"fall": z.fall, "kaempfer": z.kaempfer, "urteil": z.urteil,
                          "woerter_vorher": woerter_alt, "woerter_nachher": woerter_neu})

    # Ausschlüsse und Paardesign: ein Kampf bleibt nur, wenn beide Ecken da sind
    p = lade_pruefung()
    raus = set(p[p.urteil == "ausschliessen"].fall)
    transkripte = {f: v for f, v in transkripte.items() if f not in raus}
    ecken = pd.Series([v["fight_id"] for v in transkripte.values()]).value_counts()
    vollstaendig = set(ecken[ecken == 2].index)
    final = {f: v for f, v in transkripte.items() if v["fight_id"] in vollstaendig}

    (AUDIO / "transkripte_final.json").write_text(json.dumps(final, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.DataFrame(protokoll).to_csv(AUDIO / "korrektur_protokoll.csv", index=False)
    print(pd.DataFrame(protokoll).to_string(index=False))
    print(f"\nFinal: {len(final)} Kämpfer in {len(vollstaendig)} Kämpfen (Paardesign). "
          f"Ausgeschlossen von Hand: {len(raus)}, ohne Gegner: {len(transkripte) - len(final)}")
    print(f"Ergebnis: {AUDIO / 'transkripte_final.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vorbereiten", action="store_true")
    ap.add_argument("--anwenden", action="store_true")
    args = ap.parse_args()
    if args.vorbereiten:
        k = faelle_zur_korrektur()
        print(f"{len(k)} Fälle zur Korrektur:", k.urteil.value_counts().to_dict(), flush=True)
        lade_audio(k)
        gpu(k)
        sprecherwahl(k)
    elif args.anwenden:
        anwenden()
    else:
        ap.print_help()
