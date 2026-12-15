# Gesamtlauf: alle geprüften Interviews transkribieren und Reporter/Kämpfer trennen
#
# Eingabe:   ../data/youtube/video_zuordnung.csv           (aus video_suche.py)
#            ../annotation/video-check/daten/pruefung_MO.json   (Video-Check, nur Urteil "ja")
# Ausgabe:   ../data/audio/transkripte_gesamt.json          (pro Fall: Metadaten + Redebeiträge mit start, ende, rolle, text)
#            ../data/audio/transkripte_uebersicht.csv       (pro Fall: Länge, Sprecher, Anteil Kämpfer, Auffälligkeiten)
# Zwischenstände: ../data/audio/gesamtlauf/                 (Kapitel, Audio-Ausschnitte, Whisper, Wortzeiten, pyannote)
#
# Ablauf (wie whisper_test.py, die Modelle laufen nacheinander):
#   0. Ausschnitt pro Fall bestimmen: Kapitel des Kämpfers (start_sek bis Kapitelende) oder ganzes Einzelinterview
#   1. Tonspur laden, lokal auf den Ausschnitt schneiden (transkribiert werden nie ganze Livestreams)
#   2. Whisper large-v3   3. Wortzeiten   4. pyannote
#   5. Auswertung: Rollen pro Ausschnitt (genau ein Kämpfer: meiste Redezeit = f1, alle anderen = reporter)
#
# Start (aus diesem Ordner, venv aktiv):
#   python transkribieren.py --nur-plan      nur Ausschnitte bestimmen und in plan.csv schreiben (kein Download)
#   python transkribieren.py --test 3        erst 3 Fälle komplett durchlaufen lassen und prüfen
#   python transkribieren.py                 alle Fälle
#   python transkribieren.py --nur-auswertung   nur Schritt 5 neu (Sekunden, ohne GPU und ohne Netz)
# Abbrechen ist jederzeit möglich (Strg+C). Beim nächsten Start wird nur nachgeholt, was fehlt.
# Ein Schritt neu rechnen: die passenden Dateien in ../data/audio/gesamtlauf/<schritt>/ löschen.

import argparse
import gc
import json
import re
import subprocess
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HIER = Path(__file__).resolve().parent
DATEN = HIER.parent / "data"
ZUORDNUNG = DATEN / "youtube" / "video_zuordnung.csv"
PRUEFUNG = HIER.parent / "annotation" / "video-check" / "daten" / "pruefung_MO.json"
COOKIES = DATEN / "youtube" / "cookies.txt"            # wie in video_suche.py, nur nötig bei "confirm you're not a bot"
META = DATEN / "youtube" / "meta"                       # derselbe Cache wie video_suche.py
LAUF = DATEN / "audio" / "gesamtlauf"
ORDNER = {s: LAUF / s for s in ["audio", "text", "woerter", "sprecher"]}
for o in [META, *ORDNER.values()]:
    o.mkdir(parents=True, exist_ok=True)

GERAET = "cuda"
PAUSE_SEK = 2.0                                         # zwischen YouTube-Abfragen, sonst blockt YouTube
DOWNLOAD_THREADS = 3


def ydl_optionen(**weitere):
    opts = {"quiet": True, "no_warnings": True, **weitere}
    if COOKIES.exists():
        opts["cookiefile"] = str(COOKIES)
    return opts


# ---------- Fälle laden ----------
def lade_faelle():
    zuordnung = pd.read_csv(ZUORDNUNG, dtype=str).fillna("")
    pruefung = json.loads(PRUEFUNG.read_text(encoding="utf-8"))
    zuordnung["fall"] = zuordnung.fight_id + "_" + zuordnung.ecke
    zuordnung["urteil"] = zuordnung.fall.map(lambda f: pruefung.get(f, {}).get("urteil", ""))
    zuordnung["notiz"] = zuordnung.fall.map(lambda f: pruefung.get(f, {}).get("notiz", ""))
    faelle = zuordnung[zuordnung.urteil == "ja"].copy()
    faelle["start_sek"] = pd.to_numeric(faelle.start_sek, errors="coerce").fillna(0)
    faelle["dauer_sek"] = pd.to_numeric(faelle.dauer_min, errors="coerce") * 60
    return faelle.reset_index(drop=True)


# ---------- Schritt 0: Kapitel holen und Ausschnitt bestimmen ----------
def metadaten(video_id):
    datei = META / f"{video_id}.json"
    if datei.exists():
        m = json.loads(datei.read_text(encoding="utf-8"))
        if "kapitel" in m:
            return m
    from yt_dlp import YoutubeDL
    time.sleep(PAUSE_SEK)
    with YoutubeDL(ydl_optionen(skip_download=True, ignore_no_formats_error=True)) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
    m = {"video_id": video_id, "dauer": info.get("duration"), "kapitel": info.get("chapters") or []}
    datei.write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    return m


EINZEL_MAX_SEK = 30 * 60                                # Einzelinterviews bis 30 min werden ganz transkribiert


def norm(text):
    return unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()


ZEIT = re.compile(r"\b(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\b")


def zeit_aus_notiz(notiz):
    """Erste Zeitangabe aus Moritz' Notiz, z. B. 'Interview erst ab Minute 6:35' oder 'startet erst bei 4:34:03'."""
    treffer = ZEIT.search(notiz or "")
    if not treffer:
        return None
    h, m, s = treffer.groups()
    return int(h or 0) * 3600 + int(m) * 60 + int(s)


def ausschnitt(fall, meta):
    """Start und Ende in Sekunden ab Videobeginn."""
    dauer = meta.get("dauer") or fall.dauer_sek
    start, ende, quelle = fall.start_sek, dauer, "ganzes Video"
    if fall.typ == "einzel" and dauer <= EINZEL_MAX_SEK:
        # kurzes Einzelinterview: die Kapitel sind dort nur Themen ("Jon Jones on Dustin Poirier"), das ganze Video zählt
        start, quelle = 0.0, "ganzes Einzelvideo"
    elif fall.kapitel_titel:
        # Kapitel des Kämpfers: das Kapitel, das bei start_sek beginnt; Ende = Kapitelende.
        # Folgen direkt weitere Kapitel mit seinem Namen ("X on fight night", "X on his opponent"), gehören sie dazu.
        kapitel = sorted(meta["kapitel"], key=lambda k: k.get("start_time", 0))
        passend = [i for i, k in enumerate(kapitel) if abs(k.get("start_time", 0) - start) <= 2]
        if passend:
            i = passend[0]
            nachname = norm(fall.kaempfer).replace("-", " ").split()[-1]
            while i + 1 < len(kapitel) and nachname in norm(kapitel[i + 1].get("title", "")):
                i += 1
            ende = kapitel[i].get("end_time") or dauer
            quelle = "Kapitel" if i == passend[0] else f"{i - passend[0] + 1} Kapitel"
        else:
            naechste = [k.get("start_time", 0) for k in kapitel if k.get("start_time", 0) > start + 2]
            ende, quelle = (min(naechste), "bis nächstes Kapitel") if naechste else (dauer, "bis Videoende")
    korrektur = zeit_aus_notiz(fall.notiz)
    if korrektur is not None and start < korrektur < ende:
        start, quelle = korrektur, quelle + " + Startzeit aus Notiz"
    return float(start), float(ende), quelle


def plane(faelle):
    videos = faelle.video_id.unique().tolist()
    print(f"Schritt 0: Kapitel für {len(videos)} Videos (Cache: {META}) ...", flush=True)
    meta, fehler = {}, {}
    for i, v in enumerate(videos, 1):
        try:
            meta[v] = metadaten(v)
        except Exception as ex:
            fehler[v] = str(ex)[:150]
        if i % 25 == 0:
            print(f"  {i}/{len(videos)}", flush=True)
    zeilen = []
    for fall in faelle.itertuples():
        if fall.video_id not in meta:
            continue
        start, ende, quelle = ausschnitt(fall, meta[fall.video_id])
        zeilen.append({**fall._asdict(), "start": start, "ende": ende, "quelle": quelle})
    plan = pd.DataFrame(zeilen).drop(columns=["Index"])
    plan["minuten"] = ((plan.ende - plan.start) / 60).round(1)
    if fehler:
        print(f"  Kapitel fehlen für {len(fehler)} Videos (nächster Start versucht es erneut):", list(fehler)[:5])
    print(f"  {len(plan)} Ausschnitte, zusammen {plan.minuten.sum() / 60:.1f} Stunden Audio. Quelle:",
          plan.quelle.value_counts().to_dict(), flush=True)
    zu_lang = plan[plan.minuten > 45]
    if len(zu_lang):
        print(f"  WARNUNG: {len(zu_lang)} Ausschnitte länger als 45 min (Kapitelende prüfen):",
              zu_lang[["fall", "kaempfer", "minuten"]].values.tolist()[:5])
    plan.to_csv(LAUF / "plan.csv", index=False)
    return plan


# ---------- Schritt 1: Audio laden und auf den Ausschnitt schneiden ----------
# Ausschnitte direkt bei YouTube anzufordern ist sehr langsam (getestet: 2,5 min für 5 min Audio). Schneller:
# die Tonspur des Videos einmal ganz laden (wenige Sekunden bis 2 min), lokal mit ffmpeg schneiden, Original löschen.
# Transkribiert wird trotzdem nur der Ausschnitt.
VOLL = LAUF / "voll"
VOLL.mkdir(exist_ok=True)


def audio_datei(fall):
    treffer = [p for p in ORDNER["audio"].glob(f"{fall}.*") if not p.name.endswith(".part")]
    return treffer[0] if treffer else None


def lade_video(video_id, zeilen):
    from yt_dlp import YoutubeDL
    time.sleep(PAUSE_SEK)
    try:
        with YoutubeDL(ydl_optionen(format="bestaudio/best", outtmpl=str(VOLL / "%(id)s.%(ext)s"))) as ydl:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
        quelle = Path(ydl.prepare_filename(info))
        for z in zeilen:
            ziel = ORDNER["audio"] / f"{z.fall}{quelle.suffix}"
            # -c copy: nur schneiden, nicht neu kodieren (schnell); Whisper liest das Format später über ffmpeg
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(z.start), "-to", str(z.ende), "-i", str(quelle),
                            "-vn", "-c", "copy", str(ziel)], check=True)
        quelle.unlink()
        return None
    except Exception as ex:
        return video_id, str(ex)[:150]


def audio_laden(plan):
    fehlt = [z for z in plan.itertuples() if not audio_datei(z.fall)]
    if not fehlt:
        return
    nach_video = {}
    for z in fehlt:
        nach_video.setdefault(z.video_id, []).append(z)
    print(f"Schritt 1: Audio für {len(fehlt)} Ausschnitte aus {len(nach_video)} Videos ...", flush=True)
    t, fertig, fehler = time.time(), 0, []
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as ex:
        for ergebnis in ex.map(lambda v: lade_video(v, nach_video[v]), nach_video):
            fertig += 1
            if ergebnis:
                fehler.append(ergebnis)
            if fertig % 20 == 0:
                print(f"  {fertig}/{len(nach_video)} Videos  ({(time.time() - t) / 60:.0f} min)", flush=True)
    if fehler:
        print(f"  {len(fehler)} Videos fehlgeschlagen (nächster Start versucht es erneut):", fehler[:3], flush=True)


# ---------- Schritte 2–4: GPU, Modelle nacheinander ----------
def gib_grafikspeicher_frei():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def gpu_schritte(plan, batch):
    import whisperx
    faelle = [z.fall for z in plan.itertuples() if audio_datei(z.fall)]

    def offen(schritt, endung):
        return [f for f in faelle if not (ORDNER[schritt] / f"{f}.{endung}").exists()]

    fehlt = offen("text", "json")
    if fehlt:
        print(f"Schritt 2: Whisper für {len(fehlt)} Ausschnitte ...", flush=True)
        t = time.time()
        modell = whisperx.load_model("large-v3", GERAET, compute_type="float16", language="en")
        for i, f in enumerate(fehlt, 1):
            try:
                ergebnis = modell.transcribe(whisperx.load_audio(str(audio_datei(f))), batch_size=batch)
                (ORDNER["text"] / f"{f}.json").write_text(json.dumps(ergebnis, ensure_ascii=False), encoding="utf-8")
            except Exception as ex:
                print(f"  Fehler {f}: {str(ex)[:120]}", flush=True)
            if i % 10 == 0:
                print(f"  {i}/{len(fehlt)}  ({(time.time() - t) / i:.0f} s pro Ausschnitt)", flush=True)
        del modell
        gib_grafikspeicher_frei()

    fehlt = [f for f in offen("woerter", "json") if (ORDNER["text"] / f"{f}.json").exists()]
    if fehlt:
        print(f"Schritt 3: Wortzeiten für {len(fehlt)} Ausschnitte ...", flush=True)
        modell, info = whisperx.load_align_model(language_code="en", device=GERAET)
        for i, f in enumerate(fehlt, 1):
            try:
                text = json.loads((ORDNER["text"] / f"{f}.json").read_text(encoding="utf-8"))
                ergebnis = whisperx.align(text["segments"], modell, info, whisperx.load_audio(str(audio_datei(f))), GERAET)
                (ORDNER["woerter"] / f"{f}.json").write_text(json.dumps(ergebnis, ensure_ascii=False), encoding="utf-8")
            except Exception as ex:
                print(f"  Fehler {f}: {str(ex)[:120]}", flush=True)
            if i % 25 == 0:
                print(f"  {i}/{len(fehlt)}", flush=True)
        del modell
        gib_grafikspeicher_frei()

    fehlt = offen("sprecher", "csv")
    if fehlt:
        print(f"Schritt 4: pyannote für {len(fehlt)} Ausschnitte ...", flush=True)
        from whisperx.diarize import DiarizationPipeline
        pipeline = DiarizationPipeline(device=GERAET)     # Token aus "hf auth login"
        for i, f in enumerate(fehlt, 1):
            try:
                sprecher = pipeline(whisperx.load_audio(str(audio_datei(f))))
                sprecher[["start", "end", "speaker"]].to_csv(ORDNER["sprecher"] / f"{f}.csv", index=False)
            except Exception as ex:
                print(f"  Fehler {f}: {str(ex)[:120]}", flush=True)
            if i % 25 == 0:
                print(f"  {i}/{len(fehlt)}", flush=True)
        del pipeline
        gib_grafikspeicher_frei()


# ---------- Schritt 5: Rollen und Redebeiträge (CPU, Sekunden) ----------
def finde_rollen(sprecher):
    """Genau ein Kämpfer pro Ausschnitt: Wer am meisten redet, ist f1, alle anderen reporter."""
    sprecher = sprecher.assign(dauer=sprecher.end - sprecher.start)
    redezeit = sprecher.groupby("speaker")["dauer"].sum().sort_values(ascending=False)
    return {name: ("f1" if i == 0 else "reporter") for i, name in enumerate(redezeit.index)}, redezeit


def auswerten(plan):
    import whisperx
    transkripte, uebersicht = {}, []
    for z in plan.itertuples():
        woerter_datei, sprecher_datei = ORDNER["woerter"] / f"{z.fall}.json", ORDNER["sprecher"] / f"{z.fall}.csv"
        zeile = {"fall": z.fall, "kaempfer": z.kaempfer, "video_id": z.video_id, "kanal": z.kanal, "typ": z.typ,
                 "quelle": z.quelle, "start": z.start, "ende": z.ende, "minuten": z.minuten}
        if not (woerter_datei.exists() and sprecher_datei.exists()):
            uebersicht.append({**zeile, "status": "fehlt"})
            continue
        woerter = json.loads(woerter_datei.read_text(encoding="utf-8"))
        sprecher = pd.read_csv(sprecher_datei)
        if sprecher.empty:
            uebersicht.append({**zeile, "status": "keine Sprecher erkannt"})
            continue
        woerter = whisperx.assign_word_speakers(sprecher, woerter)
        rollen, redezeit = finde_rollen(sprecher)

        beitraege = []
        for segment in woerter["segments"]:
            for wort in segment.get("words", []):
                if "start" not in wort or "speaker" not in wort:
                    continue  # manche Wörter (z. B. Zahlen) haben keinen Zeitstempel
                rolle = rollen[wort["speaker"]]
                start, ende = round(z.start + wort["start"], 2), round(z.start + wort["end"], 2)  # Sekunden ab Videobeginn
                if beitraege and beitraege[-1]["rolle"] == rolle:
                    beitraege[-1]["ende"] = ende
                    beitraege[-1]["text"] += " " + wort["word"]
                else:
                    beitraege.append({"start": start, "ende": ende, "rolle": rolle, "text": wort["word"]})

        transkripte[z.fall] = {"fight_id": z.fight_id, "ecke": z.ecke, "kaempfer": z.kaempfer, "gegner": z.gegner,
                               "event_name": z.event_name, "date": z.date, "video_id": z.video_id,
                               "start_sek": z.start, "ende_sek": z.ende, "beitraege": beitraege}
        woerter_f1 = sum(len(b["text"].split()) for b in beitraege if b["rolle"] == "f1")
        woerter_alle = sum(len(b["text"].split()) for b in beitraege)
        anteil = woerter_f1 / woerter_alle if woerter_alle else 0
        hinweise = []
        if anteil < 0.4:
            hinweise.append("Kämpfer redet wenig (Rolle prüfen)")
        if len(redezeit) > 1 and redezeit.iloc[1] > 0.6 * redezeit.iloc[0]:
            hinweise.append("zweiter Sprecher fast so lang (Dolmetscher/Moderator?)")
        if woerter_f1 < 100:
            hinweise.append("weniger als 100 Wörter")
        if z.minuten > 35:
            hinweise.append("langer Ausschnitt (mehrere Kämpfer im Kapitel?)")
        uebersicht.append({**zeile, "status": "ok", "sprecher": len(redezeit), "woerter_kaempfer": woerter_f1,
                           "anteil_kaempfer": round(anteil, 2), "redebeitraege": len(beitraege),
                           "hinweis": "; ".join(hinweise)})

    (DATEN / "audio" / "transkripte_gesamt.json").write_text(
        json.dumps(transkripte, ensure_ascii=False, indent=1), encoding="utf-8")
    u = pd.DataFrame(uebersicht)
    u.to_csv(DATEN / "audio" / "transkripte_uebersicht.csv", index=False)
    ok = u[u.status == "ok"]
    print(f"\nSchritt 5: {len(ok)} von {len(u)} Fällen transkribiert, "
          f"{(ok.hinweis != '').sum()} mit Hinweis zum Prüfen.")
    if len(ok):
        print(f"  Wörter pro Kämpfer: Median {ok.woerter_kaempfer.median():.0f}, "
              f"Anteil Kämpfer am Text: Median {ok.anteil_kaempfer.median():.2f}")
        print("  Häufigste Hinweise:", ok.hinweis[ok.hinweis != ""].value_counts().head(5).to_dict())
    print(f"  Ergebnis: {DATEN / 'audio' / 'transkripte_gesamt.json'}")


# ---------- Hauptprogramm ----------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Gesamtlauf Transkription und Sprechertrennung")
    ap.add_argument("--test", type=int, metavar="N", help="nur die ersten N Fälle (zum Ausprobieren)")
    ap.add_argument("--nur-plan", action="store_true", help="nur Schritt 0: Ausschnitte bestimmen, plan.csv schreiben")
    ap.add_argument("--nur-auswertung", action="store_true", help="nur Schritt 5, ohne GPU und ohne Netz")
    ap.add_argument("--batch", type=int, default=16, help="Whisper batch_size (12 GB: 16, 8 GB: 8)")
    args = ap.parse_args()

    start_zeit = time.time()
    faelle = lade_faelle()
    print(f"{len(faelle)} geprüfte Fälle in {faelle.video_id.nunique()} Videos", flush=True)
    if args.test:
        faelle = faelle.head(args.test)

    if args.nur_auswertung and (LAUF / "plan.csv").exists():
        plan = pd.read_csv(LAUF / "plan.csv", dtype={"fight_id": str, "ecke": str})
        plan = plan[plan.fall.isin(faelle.fall)]
    else:
        plan = plane(faelle)
        if args.nur_plan:
            print(f"Plan: {LAUF / 'plan.csv'}")
            raise SystemExit
        audio_laden(plan)
        gpu_schritte(plan, args.batch)
    plan = plan.fillna("")
    auswerten(plan)
    print(f"Fertig nach {(time.time() - start_zeit) / 60:.1f} Minuten.")
