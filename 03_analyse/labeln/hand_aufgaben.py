# Baut die Aufgabenlisten für die zwei Handaufgaben (Label-Tools korrekt.html und fehler.html):
#
#   1. korrekt_aufgaben.json   Wortlisten-Stichprobe (ergebnisse/lexikon_stichprobe.csv): 140 Treffer, je ja/nein
#   2. fehler_aufgaben.json    Fehleranalyse (ergebnisse/fehleranalyse.csv): ein Eintrag pro Kampf, sortiert nach dem
#                              größten Schaden durch die Sprache.
#
# Start (aus dem Repo-Hauptordner):  python 03_analyse/labeln/hand_aufgaben.py
# Danach:  python 03_analyse/labeln/server.py  und  http://localhost:8767/korrekt.html  bzw.  /fehler.html
# Zurückschreiben in die CSV-Dateien:  python 03_analyse/labeln/hand_uebernehmen.py
import json
from pathlib import Path

import pandas as pd

HIER = Path(__file__).parent
ERGEBNISSE = HIER / "../ergebnisse"
TABELLE = HIER / "../../02_datenbereitstellung/data/analyse/analysetabelle.csv"

# ---------- 1. Wortlisten-Stichprobe ----------
FRAGEN = {
    "gewissheit": "Drückt der Treffer hier Gewissheit/Bestimmtheit aus?",
    "hedges": "Drückt der Treffer hier Unsicherheit/Einschränkung aus?",
    "zukunft": "Spricht der Kämpfer hier über die Zukunft (was passieren wird)?",
    "finish": "Geht es hier um ein Finish (KO, Submission, Abbruch)?",
    "ich": "Meint der Kämpfer hier sich selbst?",
    "wir": "Meint der Kämpfer hier sich und sein Team (nicht z. B. „wir Reporter“)?",
    "gegner": "Ist hier der Gegner gemeint?",
}
lexikon = pd.read_csv(ERGEBNISSE / "lexikon_stichprobe.csv")
korrekt = [{"id": str(i), "wortliste": z.wortliste, "frage": FRAGEN.get(z.wortliste, "Passt der Treffer zur Wortliste?"),
            "treffer": z.treffer, "kontext": z.kontext} for i, z in lexikon.iterrows()]
(HIER / "korrekt_aufgaben.json").write_text(json.dumps(korrekt, ensure_ascii=False, indent=1), encoding="utf-8")
print(len(korrekt), "Treffer in korrekt_aufgaben.json")

# ---------- 2. Fehleranalyse: ein Eintrag pro Kampf ----------
fehler = pd.read_csv(ERGEBNISSE / "fehleranalyse.csv")
texte = pd.read_csv(TABELLE).set_index(["fight_id", "ecke"])

aufgaben = []
for fight_id, gruppe in fehler.groupby("fight_id"):
    erste = gruppe.iloc[0]
    a, b = texte.loc[(fight_id, "R")], texte.loc[(fight_id, "B")]
    aufgaben.append({
        "id": fight_id,
        "schaden": round(gruppe.verschlechterung.max(), 3),  # größter Anstieg im Log-Loss gegenüber nur Quote
        "kaempfer_a": erste.kaempfer_a, "kaempfer_b": erste.kaempfer_b,
        "sieger": erste.kaempfer_a if erste.a_gewinnt == 1 else erste.kaempfer_b,
        "p_quote_a": erste.p_quote_a, "methode_kampf": a.methode, "event": a.event_name, "datum": a.date,
        "tags": erste.tags if isinstance(erste.tags, str) else "",
        # welche Methoden hier falsch lagen, mit ihrer Wahrscheinlichkeit für A
        "methoden": [{"methode": z.methode, "variante": z.variante, "p_methode_a": z.p_methode_a,
                      "verschlechterung": z.verschlechterung} for z in gruppe.itertuples()],
        "frage_a": a.erste_frage, "antwort_a": a.text_erste_antwort, "interview_a": a.text_interview,
        "frage_b": b.erste_frage, "antwort_b": b.text_erste_antwort, "interview_b": b.text_interview,
    })
aufgaben.sort(key=lambda x: -x["schaden"])
for rang, x in enumerate(aufgaben, 1):
    x["rang"] = rang
(HIER / "fehler_aufgaben.json").write_text(json.dumps(aufgaben, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(len(aufgaben), "Kämpfe in fehler_aufgaben.json")
