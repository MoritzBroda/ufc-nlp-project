# Videosuche: ein Media-Day-Video pro Kämpfer und Kampf aus master_fights.csv
#
# Regeln
#   - nur die Kanäle @ufc, @MMAJunkieOfficial, @MMAFightingonSBN (Tabs "videos" und "streams")
#   - Titel enthält "UFC" und "media day" (oder "media scrum", UFCs Name dafür bis ca. 2019),
#     kein Post-Fight, kein Zusammenschnitt (Highlights, Top 5) und keine Face-Offs
#   - Video hat Kapitel; Ausnahme: kurzes Einzelinterview (< 20 min) mit dem Kämpfer zuerst im Titel
#   - Upload 1 bis 10 Tage vor dem Kampf
#   - Titel passt zum Event: gleiche Nummer (UFC 300), beide Headliner-Nachnamen ("Lemos vs. Andrade")
#     oder die Stadt ("UFC Fight Night London")
#   - Kämpfer spricht selbst: ein Kapitel ist nach ihm benannt, oder sein Name steht im Titel eines kurzen Videos
#   - pro Kämpfer zuerst ein Video, in dem BEIDE Kämpfer ein Kapitel haben; nur wenn es keins gibt, ein Einzelinterview
#
# Start (aus 02_datenbereitstellung):  ../.venv/Scripts/python.exe video_suche.py
# Ergebnis: data/youtube/video_zuordnung.csv (eine Zeile pro Kämpfer und Kampf)
# Zwischenstände liegen in data/youtube/ und werden beim nächsten Lauf wiederverwendet.

import io, json, os, re, subprocess, sys, time, unicodedata, difflib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from yt_dlp import YoutubeDL

DATA = Path(__file__).resolve().parent / "data"
YT = DATA / "youtube"
META = YT / "meta"
META.mkdir(parents=True, exist_ok=True)

KANAELE = {"ufc": "UFC", "MMAJunkieOfficial": "MMA Junkie", "MMAFightingonSBN": "MMA Fighting"}
KANAL_PRIO = {"MMA Junkie": 1, "UFC": 2, "MMA Fighting": 3}
TAGE_MIN, TAGE_MAX = 1, 10
THREADS, PAUSE_SEK = 2, 2.0                               # langsam, sonst blockt YouTube
# Bei "Sign in to confirm you're not a bot": Cookies nutzen.
#   a) Datei data/youtube/cookies.txt (Export per Browser-Erweiterung "Get cookies.txt LOCALLY"), wird automatisch genommen
#   b) oder direkt aus dem Browser:  set YT_BROWSER=firefox
COOKIES = YT / "cookies.txt"
BROWSER = os.environ.get("YT_BROWSER")

RE_UFC = re.compile(r"\bUFC\b", re.I)
RE_MEDIA_DAY = re.compile(r"media[\s-]?day|media scrum", re.I)  # "Media Scrum" = UFCs Name für Media-Day-Interviews bis ca. 2019
RE_SCRUM = re.compile(r"media scrum", re.I)
RE_POST = re.compile(r"post[\s-]?(?:fight|event|show)|postfight", re.I)
RE_SCHNITT = re.compile(r"highlights?|moments|top \d+|best of|funniest|recap|countdown|preview|"
                        r"face[\s-]?offs?|staredowns?", re.I)  # Zusammenschnitte und Face-Offs (niemand spricht)
EINZEL_MAX_MIN = 20                                       # Einzelinterview nur bei kurzen Videos, nicht bei Livestreams


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return " " + re.sub(r"[^a-z0-9]+", " ", s).strip() + " "


# ---------- Schritt 1: alle Videos der Kanäle (nur Titel, schnell) ----------
def kanal_listen():
    teile = []
    for handle, kanal in KANAELE.items():
        for tab in ["videos", "streams"]:
            f = YT / f"flat_{handle}_{tab}.tsv"
            if not f.exists() or f.stat().st_size == 0:
                print("lade Liste", handle, tab, "...")
                with open(f, "w", encoding="utf-8") as out:
                    subprocess.run([sys.executable, "-m", "yt_dlp", "--flat-playlist", "--ignore-errors",
                                    "--print", "%(id)s\t%(title)s\t%(duration)s", f"https://www.youtube.com/@{handle}/{tab}"],
                                   stdout=out, stderr=subprocess.DEVNULL, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            roh = f.read_bytes()
            try:
                text = roh.decode("utf-8")
            except UnicodeDecodeError:                    # Windows-Konsole schreibt cp1252
                text = roh.decode("cp1252", errors="replace")
            d = pd.read_csv(io.StringIO(text), sep="\t", names=["video_id", "titel", "dauer"], quoting=3, dtype=str)
            d["kanal"] = kanal
            teile.append(d)
    return pd.concat(teile).drop_duplicates("video_id")


# ---------- Schritt 3: volle Metadaten (Datum, Beschreibung, Kapitel, Untertitel) ----------
def metadaten(vid):
    f = META / f"{vid}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    if "--nur-cache" in sys.argv:                         # Testlauf ohne Netz: nur bereits geladene Videos
        return dict(video_id=vid, fehler="nicht im Cache")
    time.sleep(PAUSE_SEK)                                 # YouTube blockt sonst ("confirm you're not a bot")
    try:
        opts = {"quiet": True, "skip_download": True, "no_warnings": True, "ignore_no_formats_error": True}
        if COOKIES.exists():
            opts["cookiefile"] = str(COOKIES)
        elif BROWSER:
            opts["cookiesfrombrowser"] = (BROWSER,)
        with YoutubeDL(opts) as ydl:
            i = ydl.extract_info(f"https://www.youtube.com/watch?v={vid}", download=False)
        subs = list(i.get("subtitles") or {}) + list(i.get("automatic_captions") or {})
        m = dict(video_id=vid, upload=i.get("upload_date"), dauer=i.get("duration"),
                 beschreibung=i.get("description") or "", kapitel=i.get("chapters") or [],
                 en_untertitel=any(s == "en" or s.startswith("en-") for s in subs))
    except Exception as ex:
        return dict(video_id=vid, fehler=str(ex)[:200])  # nicht speichern -> nächster Lauf versucht es neu
    f.write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    return m


# ---------- Namen und Events vergleichen ----------
def nachnamen(name):
    t = [x for x in norm(name).split() if x not in ("jr", "sr", "ii", "iii")]
    return t[1:] if len(t) > 1 else t


def aehnlich(a, b):
    """Tippfehler-Treffer: ganzer Name >= 0.85 ähnlich UND Vorname >= 0.75 ähnlich.
    "Jamal Hill" ~ "Jamahal Hill" ja, "Antonina Shevchenko" ~ "Valentina Shevchenko" nein (Schwestern)."""
    a, b = a.strip(), b.strip()
    if difflib.SequenceMatcher(None, a, b).ratio() < 0.85:
        return False
    return difflib.SequenceMatcher(None, a.split()[0], b.split()[0]).ratio() >= 0.75


def name_im_text(name, text, andere_nachnamen):
    """Name annähernd im Text: ganzer Name, eindeutiger Nachname oder Tippfehler-Treffer."""
    n = norm(name)
    if n in text:
        return True
    nach = [x for x in nachnamen(name) if len(x) >= 4]
    if any(f" {x} " in text and x not in andere_nachnamen for x in nach):
        return True
    k = len(n.split())                                    # gleiche Wortzahl im Text, Ähnlichkeit >= 0.85
    w = text.split()
    kand = {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}
    return any(aehnlich(n, c) for c in difflib.get_close_matches(n.strip(), kand, n=3, cutoff=0.85))


# Frühere Namen und Kampfnamen (UFCStats-Name -> wie er in älteren Videos heißt), wie im Betting-Mapping im Notebook
ALIAS = {
    "King Green": ["Bobby Green"], "Ian Machado Garry": ["Ian Garry"], "Joanne Wood": ["Joanne Calderwood"],
    "Katlyn Cerminara": ["Katlyn Chookagian"], "Tecia Pennington": ["Tecia Torres"], "Ariane da Silva": ["Ariane Lipski"],
    "Nina Nunes": ["Nina Ansaroff"], "Yana Santos": ["Yana Kunitskaya"], "Veronica Hardy": ["Veronica Macedo"],
    "Cheyanne Vlismas": ["Cheyanne Buys"], "Brianna Fortino": ["Brianna Van Buren"], "Cristiane Justino": ["Cris Cyborg"],
    "Khaos Williams": ["Kalinn Williams"], "Patricio Pitbull": ["Patricio Freire"], "Zhang Weili": ["Weili Zhang"],
    "Michelle Waterson-Gomez": ["Michelle Waterson"], "Michael Trizano": ["Mike Trizano"],
    "Antonio Rodrigo Nogueira": ["Minotauro Nogueira"], "Quinton Jackson": ["Rampage Jackson"],
}


def varianten(name):
    return [name] + ALIAS.get(name, [])


def kapitel_start(name, kapitel):
    """Kapitel, das mit dem Namen des Kämpfers BEGINNT (Uhrzeit "p.m." oder "UFC" davor wird ignoriert):
    - ganzer Name (auch mit Tippfehler oder früherem Namen): "Maycee Barber – No. 14 …", "Jamal Hill interview"
    - Vor- und Nachname mit Spitzname dazwischen: "Mauricio Shogun Rua interview"
    - nur der Nachname, wenn das Kapitel aus einem Wort besteht: "Pereira"
    Nicht: "Israel Adesanya on Robert Whittaker" (spricht Adesanya), "Trevin Jones" (nicht Jon Jones)."""
    for n in varianten(name):
        nt = norm(n).split()
        nach = [x for x in nachnamen(n) if len(x) >= 3]
        for k in kapitel:
            t = norm(k.get("title", "")).split()
            while t and (t[0] in ("a", "p", "m", "ufc") or t[0].isdigit()):
                t = t[1:]
            if not t:
                continue
            kopf = " ".join(t[:len(nt)])
            treffer = (kopf == " ".join(nt)
                       or aehnlich(kopf, " ".join(nt))
                       or (len(nt) >= 2 and t[0] == nt[0] and set(nt) <= set(t[:len(nt) + 1]))
                       or (len(t) == 1 and t[0] in nach))
            if treffer:
                return int(k.get("start_time") or 0), k.get("title", "")
    return None, None


def event_passt(event_name, titel, ort=""):
    t = norm(titel)
    nr = re.match(r"\s*UFC (\d+)\b", event_name)
    if nr and f" ufc {nr.group(1)} " in t:
        return True
    stadt = norm(str(ort).split(",")[0]).strip()            # "UFC Fight Night London: …" (nur zusammen mit dem Zeitfenster)
    if len(stadt) >= 4 and stadt not in ("las vegas",) and re.search(rf" ufc (fight night )?{re.escape(stadt)} ", t):
        return True
    teil = event_name.split(":")[-1]
    if " vs" not in teil.lower():
        return False
    seiten = re.split(r"\s+vs\.?\s+", teil, flags=re.I)[:2]
    return all(any(f" {x} " in t for x in nachnamen(s) if len(x) >= 3) for s in seiten)


# ---------- Hauptprogramm ----------
def main():
    F = pd.read_csv(DATA / "master_fights.csv", parse_dates=["date"])
    zahlen = {"Kämpfe in master_fights": len(F)}

    V = kanal_listen()
    zahlen["Videos in den 3 Kanälen"] = len(V)
    V = V[V.titel.str.contains(RE_UFC, na=False)]
    zahlen["… mit UFC im Titel"] = len(V)
    V = V[V.titel.str.contains(RE_MEDIA_DAY, na=False)]
    zahlen["… und Media Day"] = len(V)
    V = V[~V.titel.str.contains(RE_POST, na=False)]
    zahlen["… und kein Post-Fight"] = len(V)
    V = V[~V.titel.str.contains(RE_SCHNITT, na=False)]
    zahlen["… und kein Zusammenschnitt (Highlights, Top 5)"] = len(V)

    print(f"Metadaten für {len(V)} Videos (Cache: {META}) ...")
    with ThreadPoolExecutor(THREADS) as ex:
        M = pd.DataFrame(list(ex.map(metadaten, V.video_id)))
    fehler = int(M.fehler.notna().sum()) if "fehler" in M else 0
    if fehler:
        print(f"WARNUNG: {fehler} Videos ohne Metadaten (YouTube-Block?). Später einfach erneut starten.")
    V = V.drop(columns="dauer").merge(M, on="video_id")
    V = V[V.upload.notna()]
    V["upload"] = pd.to_datetime(V.upload, format="%Y%m%d")
    V["hat_kapitel"] = V.kapitel.map(len) > 0
    V["scrum"] = V.titel.str.contains(RE_SCRUM, na=False)
    zahlen["… Metadaten geladen"] = len(V)
    zahlen["… davon Media Scrum (Einzelvideo, Kapitel nicht nötig)"] = int(V.scrum.sum())
    zahlen["… davon mit Kapiteln"] = int(V.hat_kapitel.sum())
    zahlen["… davon mit Kapiteln und en-Untertiteln"] = int((V.hat_kapitel & V.en_untertitel).sum())
    V.drop(columns=["beschreibung", "kapitel"]).to_csv(YT / "kandidaten.csv", index=False)

    # Kämpfe pro Event mit Videos im Zeitfenster und passendem Titel
    zeilen = []
    for (event, datum, ort), g in F.groupby(["event_name", "date", "location"]):
        fenster = V[((datum - V.upload).dt.days >= TAGE_MIN) & ((datum - V.upload).dt.days <= TAGE_MAX)]
        fenster = fenster[fenster.titel.map(lambda t: event_passt(event, t, ort))]
        if fenster.empty:
            continue
        alle_nach = {x for n in pd.concat([g.R_fighter, g.B_fighter]) for x in nachnamen(n)}
        alle_kaempfer = set(g.R_fighter) | set(g.B_fighter)
        for v in fenster.itertuples():
            text = norm(v.titel + " " + v.beschreibung + " " + " ".join(k.get("title", "") for k in v.kapitel))
            titel_n = norm(v.titel)
            kurz = (v.dauer or 0) / 60 < EINZEL_MAX_MIN
            # Einzelvideo: kurz und ein Kämpfer im Titel -> nur er spricht, Kapitel über den Gegner zählen nicht
            im_titel_alle = {n for n in alle_kaempfer
                             if any(name_im_text(x, titel_n, alle_nach - set(nachnamen(n))) for x in varianten(n))}
            einzelvideo = kurz and len(im_titel_alle) > 0
            if einzelvideo:                                  # "Tai Tuivasa on Greg Hardy": nur der zuerst Genannte spricht
                def pos(n):
                    stellen = [titel_n.find(f" {x} ") for v_ in varianten(n) for x in [norm(v_).strip()] + nachnamen(v_)]
                    stellen = [p for p in stellen if p >= 0]
                    return min(stellen) if stellen else 10**6
                im_titel_alle = {min(im_titel_alle, key=pos)}
            for f in g.itertuples():
                for ecke, me, op in [("R", f.R_fighter, f.B_fighter), ("B", f.B_fighter, f.R_fighter)]:
                    if einzelvideo and me not in im_titel_alle:
                        continue
                    andere = alle_nach - set(nachnamen(me))
                    start, kap = kapitel_start(me, v.kapitel)
                    if start is None and not any(name_im_text(n, text, andere) for n in varianten(me)):
                        continue                                      # Name muss in Titel/Beschreibung/Kapiteln stehen
                    im_titel = kurz and me in im_titel_alle
                    if start is None and not im_titel:               # nur erwähnt, spricht nicht selbst
                        continue
                    zeilen.append(dict(
                        fight_id=f.fight_id, date=datum.date(), event_name=event, ecke=ecke, kaempfer=me, gegner=op,
                        video_id=v.video_id, url=f"https://www.youtube.com/watch?v={v.video_id}", kanal=v.kanal,
                        titel=v.titel, upload=v.upload.date(), tage_vorher=(datum - v.upload).days,
                        dauer_min=round((v.dauer or 0) / 60, 1), hat_kapitel=v.hat_kapitel, en_untertitel=v.en_untertitel,
                        scrum=v.scrum, start_sek=start if start is not None else 0, kapitel_titel=kap,
                        gegner_im_video=(kapitel_start(op, v.kapitel)[0] is not None    # Gegner hat eigenes Kapitel
                                         and (not einzelvideo or op in im_titel_alle)),
                        einzel=start is None and im_titel))
    K = pd.DataFrame(zeilen)
    K.to_csv(YT / "treffer_alle.csv", index=False)

    def auswahl(K):
        # Rang: beide Kämpfer im Video > Kapitel des Kämpfers gefunden > Kanal > nah am Kampf
        K = K.assign(r1=~K.gegner_im_video, r2=K.kapitel_titel.isna(), r3=K.kanal.map(KANAL_PRIO))
        K = K.sort_values(["fight_id", "ecke", "r1", "r2", "r3", "tage_vorher"])
        W = K.groupby(["fight_id", "ecke"]).head(1).drop(columns=["r1", "r2", "r3"])
        W["typ"] = W.gegner_im_video.map({True: "beide", False: "einzel"})
        return W

    def abgedeckt(W):
        return int((W.groupby("fight_id").size() == 2).sum())

    # erlaubt: Videos mit Kapiteln, dazu kurze Einzelinterviews (Media Day/Scrum, Kämpfer zuerst im Titel).
    # Einzelinterviews nur, wenn es kein Video mit beiden gibt (Rang in auswahl), und nur Kämpfe mit Video für BEIDE.
    W = auswahl(K[K.hat_kapitel | K.einzel])
    voll = W[W.groupby("fight_id").fight_id.transform("size") == 2]
    zahlen["Kämpfe mit Video für beide Kämpfer"] = voll.fight_id.nunique()
    zahlen["… davon beide im selben Video"] = int((voll[voll.typ == "beide"].groupby("fight_id").size() == 2).sum())
    zahlen["… davon mit mind. einem Einzelinterview"] = voll[voll.typ == "einzel"].fight_id.nunique()
    zahlen["… davon mit mind. einem Media Scrum"] = voll[voll.scrum].fight_id.nunique()
    zahlen["… davon beide Kämpfer mit en-Untertiteln"] = int((voll[voll.en_untertitel].groupby("fight_id").size() == 2).sum())
    zahlen["Kämpfe mit Video nur für einen Kämpfer (nicht im Prüf-Tool)"] = W.fight_id.nunique() - voll.fight_id.nunique()

    voll.sort_values(["date", "event_name", "fight_id", "ecke"]).to_csv(YT / "video_zuordnung.csv", index=False)
    W[~W.fight_id.isin(voll.fight_id)].to_csv(YT / "video_zuordnung_nur_einer.csv", index=False)
    pd.Series(zahlen).to_csv(YT / "zahlen.csv", header=["anzahl"])
    print()
    for k, v in zahlen.items():
        print(f"{k:60} {v:>7}")
    print("\nTage vor dem Kampf:", voll.tage_vorher.value_counts().sort_index().to_dict())
    print("Jahre (abgedeckte Kämpfe):", voll.drop_duplicates("fight_id").date.map(lambda d: d.year).value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
