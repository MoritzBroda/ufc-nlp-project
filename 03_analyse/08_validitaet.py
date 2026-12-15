# Schritt 5: Validität. Kann man den Ergebnissen trauen?
#
#   a) Permutationstest: Wir mischen die Sprachmerkmale zufällig zwischen den Kämpfen (Quote und Sieger bleiben).
#      Danach kann Sprache nichts mehr erklären. Wie oft ist die Verbesserung gegenüber der Quote mit gemischten
#      Merkmalen genauso groß wie mit den echten? Dieser Anteil ist der p-Wert.
#   b) Fehleranalyse: Bei welchen Kämpfen macht die Sprache die Vorhersage am stärksten SCHLECHTER als die
#      Quote allein? Diese Fälle bekommen automatische Merkmale (Überraschung, kurze Antwort, ...). Die Spalte
#      "fehlertyp" füllen wir beim Lesen von Hand.
#   c) LLM: Hält es das Schema ein, und antwortet es bei gleicher Frage immer gleich (Lauf 1-3)?
#   d) Wortlisten: Anteil richtiger Treffer, sobald die Spalte "korrekt" in lexikon_stichprobe.csv gefüllt ist.
# Bootstrap-Intervalle stehen schon in 02_effekte.py und 07_methodenvergleich.py.
#
# Start (aus dem Repo-Hauptordner):  python 03_analyse/08_validitaet.py      (ca. 5 Minuten)
# Schreibt:  ergebnisse/permutation.csv, ergebnisse/fehleranalyse.csv, ergebnisse/fehlertypen.csv, fehlertypen_hand.csv,
#            ergebnisse/llm_pruefung.json, ergebnisse/lexikon_pruefung.csv

import json

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

from gemeinsam import ERGEBNISSE, kreuzvalidierung, lade_kaempfer, mache_paare, standardisiere

PERMUTATIONEN = 200
STUFE1 = ["gewissheit", "hedges", "zukunft", "finish", "gegner_anteil", "ich", "wir", "woerter", "vader",
          "nrc_fear", "nrc_joy", "nrc_anticipation", "nrc_trust", "nrc_anger", "nrc_sadness", "nrc_positive",
          "nrc_negative"]
STUFE4 = ["llm_zuversicht", "llm_angespannt", "llm_locker"]
VARIANTEN = {"antwort": "erste Antwort", "interview": "ganzes Interview"}

kaempfer = lade_kaempfer().merge(pd.read_csv(ERGEBNISSE / "llm.csv"), on="fall")
paare = mache_paare(kaempfer, [f"{v}_{m}" for v in VARIANTEN for m in STUFE1 + STUFE4])
y = paare.y.values
quote = (paare[["quote"]] * 10).reset_index(drop=True)
folds = [list(StratifiedKFold(n_splits=5, shuffle=True, random_state=1).split(paare, y))]

# ---------- a) Permutationstest ----------
basis = log_loss(y, kreuzvalidierung(quote, y, folds)[0])
rng = np.random.default_rng(42)
permutation = []
for variante, varianten_name in VARIANTEN.items():
    for stufe, merkmale in [("1 Wortlisten", STUFE1), ("4 LLM", STUFE4)]:
        sprache = pd.DataFrame({m: standardisiere(paare[f"{variante}_{m}"]).values for m in merkmale}).fillna(0)
        echt = basis - log_loss(y, kreuzvalidierung(pd.concat([quote, sprache], axis=1), y, folds)[0])
        gemischt = []
        for _ in range(PERMUTATIONEN):
            durcheinander = sprache.iloc[rng.permutation(len(sprache))].reset_index(drop=True)
            gemischt.append(basis - log_loss(y, kreuzvalidierung(pd.concat([quote, durcheinander], axis=1), y, folds)[0]))
        p = (1 + sum(g >= echt for g in gemischt)) / (1 + PERMUTATIONEN)
        permutation.append({"stufe": stufe, "variante": varianten_name, "verbesserung_echt": echt,
                            "verbesserung_gemischt_mittel": np.mean(gemischt),
                            "gemischt_95_%": np.percentile(gemischt, 95), "p": p, "permutationen": PERMUTATIONEN,
                            "verteilung": json.dumps([round(g, 5) for g in gemischt])})
        print("Permutationstest:", stufe, varianten_name, f"p = {p:.3f}", flush=True)
pd.DataFrame(permutation).to_csv(ERGEBNISSE / "permutation.csv", index=False)

# ---------- b) Fehleranalyse ----------
vorhersagen = pd.read_csv(ERGEBNISSE / "vorhersagen.csv")
rot = kaempfer[kaempfer.ecke == "R"].set_index("fight_id")
blau = kaempfer[kaempfer.ecke == "B"].set_index("fight_id")
aerger_grenze = kaempfer.interview_nrc_anger.quantile(0.75)


def verlust(p, y):
    # Beitrag eines Kampfes zum Log-Loss
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def merkmale_des_kampfes(fight_id, a_gewinnt, p_quote_a):
    a, b = rot.loc[fight_id], blau.loc[fight_id]
    tags = []
    if (p_quote_a > 0.5) != bool(a_gewinnt):
        tags.append("Überraschung (Außenseiter gewinnt)")
    if min(a.woerter_erste_antwort, b.woerter_erste_antwort) < 15:
        tags.append("kurze erste Antwort")
    if not (a.standardfrage or b.standardfrage):
        tags.append("keine Standardfrage")
    if str(a.methode).startswith(("KO", "TKO", "Submission")):
        tags.append("Finish")
    if "Split" in str(a.methode):
        tags.append("Split Decision")
    if a.titelkampf:
        tags.append("Titelkampf")
    if max(a.interview_nrc_anger, b.interview_nrc_anger) > aerger_grenze:
        tags.append("viel Ärger-Wörter (Trash Talk?)")
    if "unclear" in (a.interview_llm_label, b.interview_llm_label, a.antwort_llm_label, b.antwort_llm_label):
        tags.append("LLM: unklar")
    return tags, a, b


fehler = []
for spalte in [s for s in vorhersagen.columns if " | " in s and not s.startswith("0 ")]:
    stufe, variante = spalte.split(" | ")
    basis_spalte = f"0 Quote | {variante}"
    schlechter = verlust(vorhersagen[spalte], vorhersagen.a_gewinnt) - verlust(vorhersagen[basis_spalte], vorhersagen.a_gewinnt)
    for i in schlechter.nlargest(15).index:
        z = vorhersagen.loc[i]
        tags, a, b = merkmale_des_kampfes(z.fight_id, z.a_gewinnt, z.p_quote_a)
        fehler.append({"methode": stufe, "variante": VARIANTEN[variante], "fight_id": z.fight_id,
                       "kaempfer_a": z.kaempfer_a, "kaempfer_b": z.kaempfer_b, "a_gewinnt": int(z.a_gewinnt),
                       "p_quote_a": round(z.p_quote_a, 3), "p_methode_a": round(z[spalte], 3),
                       "verschlechterung": round(schlechter[i], 3), "tags": "; ".join(tags),
                       "antwort_a": str(a.text_erste_antwort)[:400], "antwort_b": str(b.text_erste_antwort)[:400],
                       "fehlertyp": ""})
fehler = pd.DataFrame(fehler)
# Schon von Hand eingetragene Fehlertypen behalten (pro Kampf: steht ein Kampf bei mehreren Methoden, reicht ein Eintrag)
alt_datei = ERGEBNISSE / "fehleranalyse.csv"
if alt_datei.exists():
    alt = pd.read_csv(alt_datei, dtype={"fehlertyp": str})
    alt = alt[alt.fehlertyp.fillna("").str.strip() != ""]
    von_hand = alt.groupby("fight_id").fehlertyp.first()
    fehler["fehlertyp"] = fehler.fight_id.map(von_hand).fillna("")
    print(f"Fehlertypen von Hand übernommen: {len(von_hand)} Kämpfe")
fehler.to_csv(alt_datei, index=False)

# Wie häufig ist jedes Merkmal unter den Fehlern im Vergleich zu allen Kämpfen?
alle_tags = [merkmale_des_kampfes(z.fight_id, z.a_gewinnt, z.p_quote_a)[0] for z in vorhersagen.itertuples()]
namen = sorted({t for tags in alle_tags for t in tags})
fehlertypen = pd.DataFrame([{
    "merkmal": name,
    "anteil_fehler_%": 100 * fehler.tags.str.contains(name, regex=False).mean(),
    "anteil_alle_%": 100 * np.mean([name in tags for tags in alle_tags]),
} for name in namen])
fehlertypen["faktor"] = fehlertypen["anteil_fehler_%"] / fehlertypen["anteil_alle_%"]
fehlertypen.sort_values("faktor", ascending=False).to_csv(ERGEBNISSE / "fehlertypen.csv", index=False)
print(fehlertypen.round(1).to_string(index=False))

# Von Hand eingetragene Fehlertypen (labeln/fehler.html): wie oft welcher Hauptgrund, gezählt pro Kampf
von_hand = fehler.drop_duplicates("fight_id")
von_hand = von_hand[von_hand.fehlertyp.fillna("").str.strip() != ""]
typ = von_hand.fehlertyp.str.split(" | ", regex=False).str[0]
fehlertypen_hand = typ.value_counts().rename_axis("fehlertyp").reset_index(name="kaempfe")
fehlertypen_hand["anteil_%"] = 100 * fehlertypen_hand.kaempfe / max(len(von_hand), 1)
fehlertypen_hand.to_csv(ERGEBNISSE / "fehlertypen_hand.csv", index=False)
print("Fehlertypen von Hand:", len(von_hand), "Kämpfe")

# ---------- c) LLM: Schema und gleiche Antworten ----------
roh = pd.read_json(ERGEBNISSE / "llm_roh.jsonl", lines=True)
stichprobe = roh[roh.variante == "antwort"].pivot_table(index="fall", columns="lauf", values="confidence", aggfunc="first")
stichprobe = stichprobe.dropna()
gleich = (stichprobe[1] == stichprobe[2]) & (stichprobe[1] == stichprobe[3])
llm_pruefung = {
    "aufrufe": len(roh),
    "schema_ok_%": 100 * roh.schema_ok.mean(),
    "unclear_%": 100 * (roh.confidence == "unclear").mean(),
    "determinismus_faelle": len(stichprobe),
    "determinismus_gleich_%": 100 * gleich.mean() if len(stichprobe) else None,
    "sekunden_antwort": roh[roh.variante == "antwort"].sekunden.median(),
    "sekunden_interview": roh[roh.variante == "interview"].sekunden.median(),
    "verteilung": {v: roh[(roh.lauf == 1) & (roh.variante == v)].confidence.value_counts().to_dict()
                   for v in ["antwort", "interview"]},
}
(ERGEBNISSE / "llm_pruefung.json").write_text(json.dumps(llm_pruefung, indent=1, ensure_ascii=False), encoding="utf-8")
print(llm_pruefung)

# ---------- d) Wortlisten-Stichprobe ----------
lexikon = pd.read_csv(ERGEBNISSE / "lexikon_stichprobe.csv", dtype={"korrekt": str})
geprueft = lexikon[lexikon.korrekt.fillna("").str.strip() != ""]
pruefung = geprueft.groupby("wortliste").korrekt.apply(lambda k: 100 * (k.str.lower().str.strip() == "ja").mean())
pd.DataFrame({"wortliste": lexikon.wortliste.unique()}).assign(
    geprueft=lambda d: d.wortliste.map(geprueft.wortliste.value_counts()).fillna(0).astype(int),
    richtig_prozent=lambda d: d.wortliste.map(pruefung),
).to_csv(ERGEBNISSE / "lexikon_pruefung.csv", index=False)
print("Wortlisten geprüft:", len(geprueft), "von", len(lexikon))
