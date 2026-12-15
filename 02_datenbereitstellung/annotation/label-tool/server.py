# Startet das Label-Tool auf http://localhost:8765 und speichert automatisch nach 02_datenbereitstellung/annotation/label-tool/daten/.
# Start: python 02_datenbereitstellung/annotation/label-tool/server.py   (Beenden: Strg+C)
import http.server, json, pathlib, re, sys, webbrowser

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "daten"
DATA.mkdir(exist_ok=True)


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(ROOT), **k)

    def do_POST(self):
        if self.path != "/save":
            return self.send_error(404)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        name = re.sub(r"\W+", "_", body.get("labeler") or "anon", flags=re.ASCII)
        (DATA / f"segmente_{name}.json").write_text(json.dumps(body, indent=2, ensure_ascii=False), encoding="utf-8")
        self.send_response(204)
        self.end_headers()

    def log_message(self, *a):
        pass


print("Label-Tool läuft: http://localhost:8765   (Beenden: Strg+C)")
if "--no-browser" not in sys.argv:
    webbrowser.open("http://localhost:8765")
http.server.ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
