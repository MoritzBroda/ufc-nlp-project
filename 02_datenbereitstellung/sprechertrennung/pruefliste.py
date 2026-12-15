# Prüfliste für die transkribierten Interviews: alle Fälle mit Hinweis + 20 Zufallsfälle ohne Hinweis
# Start (aus diesem Ordner):  python pruefliste.py
# Erzeugt in ../data/audio/:
#   pruefliste.html               zum Lesen im Browser (Link springt im Video zur richtigen Stelle)
#   pruefung_transkripte.csv      Spalte "urteil" ausfüllen: ok / ausschliessen, dazu "grund"
# Die CSV wird nicht überschrieben, wenn sie schon existiert (sonst wären deine Urteile weg).

import html
import json
from pathlib import Path

import pandas as pd

AUDIO = Path(__file__).resolve().parent.parent / "data" / "audio"
transkripte = json.loads((AUDIO / "transkripte_gesamt.json").read_text(encoding="utf-8"))
uebersicht = pd.read_csv(AUDIO / "transkripte_uebersicht.csv").fillna("")
uebersicht = uebersicht[uebersicht.status == "ok"]

mit_hinweis = uebersicht[uebersicht.hinweis != ""]
stichprobe = uebersicht[uebersicht.hinweis == ""].sample(20, random_state=42)  # fester Seed: dieselbe Stichprobe für beide
pruefen = pd.concat([mit_hinweis.assign(gruppe="Hinweis"), stichprobe.assign(gruppe="Stichprobe")])


def auszug(beitraege, rolle, anzahl, zeichen=350):
    teile = [b for b in beitraege if b["rolle"] == rolle][:anzahl]
    return [(b["start"], b["text"].strip()[:zeichen]) for b in teile]


def zeit(sek):
    sek = int(sek)
    return f"{sek // 3600}:{sek % 3600 // 60:02d}:{sek % 60:02d}"


karten = []
for nr, z in enumerate(pruefen.itertuples(), 1):
    t = transkripte[z.fall]
    link = f"https://www.youtube.com/watch?v={t['video_id']}&t={int(t['start_sek'])}s"
    kaempfer = "".join(f"<p><a href='https://www.youtube.com/watch?v={t['video_id']}&t={int(s)}s' target='_blank'>{zeit(s)}</a> "
                       f"{html.escape(x)}</p>" for s, x in auszug(t["beitraege"], "f1", 4))
    reporter = "".join(f"<p><a href='https://www.youtube.com/watch?v={t['video_id']}&t={int(s)}s' target='_blank'>{zeit(s)}</a> "
                       f"{html.escape(x)}</p>" for s, x in auszug(t["beitraege"], "reporter", 3, 200))
    karten.append(f"""
<section>
  <h2>{nr}. {html.escape(t['kaempfer'])} <small>vs. {html.escape(t['gegner'])} · {html.escape(t['event_name'])} · {t['date']}</small></h2>
  <p class="meta">{z.gruppe} · <b>{html.escape(z.hinweis) or '–'}</b> · {z.minuten} min · {int(z.woerter_kaempfer)} Wörter Kämpfer ·
     Anteil {z.anteil_kaempfer} · {int(z.sprecher)} Sprecher · <a href="{link}" target="_blank">Video ab Ausschnitt</a> · Fall {z.fall}</p>
  <div class="spalten"><div><h3>Kämpfer (f1)</h3>{kaempfer}</div><div><h3>Reporter</h3>{reporter}</div></div>
</section>""")

(AUDIO / "pruefliste.html").write_text(f"""<!doctype html><html lang="de"><meta charset="utf-8"><title>Prüfliste Transkripte</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1100px;margin:auto;padding:16px;line-height:1.4}}
section{{border:1px solid #ccc;border-radius:10px;padding:12px 16px;margin:14px 0}} h2{{margin:0 0 4px;font-size:18px}}
small,.meta{{color:#666;font-size:13px}} .spalten{{display:grid;grid-template-columns:3fr 2fr;gap:16px}} h3{{font-size:14px;margin:8px 0 4px}}
p{{margin:4px 0;font-size:14px}}</style>
<h1>Prüfliste Transkripte ({len(pruefen)} Fälle)</h1>
<p>Pro Fall: Redet unter „Kämpfer“ wirklich der genannte Kämpfer selbst, auf Englisch, und ist es der richtige? Urteil in <code>pruefung_transkripte.csv</code> eintragen.</p>
{''.join(karten)}</html>""", encoding="utf-8")

csv = AUDIO / "pruefung_transkripte.csv"
if not csv.exists():
    pruefen.assign(urteil="", grund="")[["fall", "gruppe", "kaempfer", "hinweis", "urteil", "grund"]].to_csv(csv, index=False)
print(f"{len(mit_hinweis)} mit Hinweis + {len(stichprobe)} Stichprobe")
print(f"Lesen:     {AUDIO / 'pruefliste.html'}")
print(f"Ausfüllen: {csv}")
