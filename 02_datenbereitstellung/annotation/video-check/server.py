# Video-Check: jede Zuordnung Video <-> Kämpfer/Kampf per Wischen prüfen.
# Start (aus dem Repo-Hauptordner):  python 02_datenbereitstellung/annotation/video-check/server.py   ->  http://localhost:8766
# Liest:      02_datenbereitstellung/data/youtube/video_zuordnung.csv  (aus video_suche.py)
# Speichert:  02_datenbereitstellung/annotation/video-check/daten/pruefung_<name>.json  (nach jeder Entscheidung)
import csv, http.server, json, pathlib, re, sys, webbrowser

ROOT = pathlib.Path(__file__).resolve().parent
REPO = ROOT.parent.parent.parent
CSV = REPO / "02_datenbereitstellung" / "data" / "youtube" / "video_zuordnung.csv"
DATA = ROOT / "daten"
DATA.mkdir(exist_ok=True)

# Diese Spalten bekommt das Tool. Ergebnis und Odds bewusst NICHT, damit blind geprüft wird.
SPALTEN = ["fight_id", "date", "event_name", "ecke", "kaempfer", "gegner", "video_id", "url", "kanal", "titel",
           "upload", "tage_vorher", "dauer_min", "en_untertitel", "start_sek", "kapitel_titel", "typ"]


def datei(name):
    return DATA / f"pruefung_{re.sub(r'[^A-Za-z0-9_-]+', '_', name or 'anon')}.json"


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(ROOT), **k)

    def antwort(self, obj):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/zuordnung"):
            with open(CSV, encoding="utf-8") as f:
                rows = [{k: r.get(k, "") for k in SPALTEN} for r in csv.DictReader(f)]
            return self.antwort(rows)
        if self.path.startswith("/pruefung"):
            name = self.path.partition("name=")[2]
            f = datei(name)
            return self.antwort(json.loads(f.read_text(encoding="utf-8")) if f.exists() else {})
        return super().do_GET()

    def do_POST(self):
        if self.path != "/save":
            return self.send_error(404)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        datei(body.get("name")).write_text(json.dumps(body.get("entscheidungen", {}), indent=1, ensure_ascii=False), encoding="utf-8")
        self.send_response(204)
        self.end_headers()

    def log_message(self, *a):
        pass


if not CSV.exists():
    sys.exit(f"Fehlt: {CSV}\nErst 02_datenbereitstellung/video_suche.py laufen lassen.")
print("Video-Check läuft: http://localhost:8766   (Beenden: Strg+C)")
if "--no-browser" not in sys.argv:
    webbrowser.open("http://localhost:8766")
http.server.ThreadingHTTPServer(("127.0.0.1", 8766), Handler).serve_forever()
