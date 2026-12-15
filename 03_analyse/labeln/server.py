# Label-Tool für die Zuversicht: http://localhost:8767
# Start (aus dem Repo-Hauptordner):  python 03_analyse/labeln/server.py      (Beenden: Strg+C)
# Liest:     stichprobe.json (aus stichprobe.py)
# Speichert: labels_<name>.json nach jeder Entscheidung
import http.server
import json
import re
import webbrowser
from pathlib import Path

HIER = Path(__file__).parent


def datei(name):
    return HIER / f"labels_{re.sub(r'[^A-Za-z0-9_-]+', '_', name or 'anon')}.json"


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(HIER), **kwargs)

    def do_GET(self):
        if self.path.startswith("/labels"):
            f = datei(self.path.partition("name=")[2])
            inhalt = f.read_text(encoding="utf-8") if f.exists() else "{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(inhalt.encode("utf-8"))
            return
        super().do_GET()

    def do_POST(self):
        daten = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        datei(daten["name"]).write_text(json.dumps(daten["labels"], indent=1, ensure_ascii=False), encoding="utf-8")
        self.send_response(204)
        self.end_headers()

    def log_message(self, *args):
        pass


print("Label-Tool läuft: http://localhost:8767   (Beenden: Strg+C)")
webbrowser.open("http://localhost:8767")
http.server.ThreadingHTTPServer(("127.0.0.1", 8767), Handler).serve_forever()
