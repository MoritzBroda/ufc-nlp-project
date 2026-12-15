# Erzeugt alle Tabellen (tables/*.tex) und Grafiken (images/*.pdf) für das Paper direkt aus 03_analyse/ergebnisse/.
# Nach jedem neuen Analyse-Lauf einfach neu starten, dann stimmen alle Zahlen im Paper automatisch.
#
# Start (aus dem Repo-Hauptordner):  python 04_nutzbarmachung/paper/erzeuge_tabellen_abbildungen.py
import json
import re
import shutil
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HIER = Path(__file__).parent
ERG = HIER / "../../03_analyse/ergebnisse"
DATEN = HIER / "../../02_datenbereitstellung/data/analyse"
TAB = HIER / "tables"
BILD = HIER / "images"
TAB.mkdir(exist_ok=True)
BILD.mkdir(exist_ok=True)

BLAU, ORANGE, GRAU = "#257de0", "#f47230", "#888888"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif",
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})  # nichts abschneiden (lange Achsenbeschriftungen)

# englische Namen für Merkmale, Texte und Stufen
MERKMAL = {"gewissheit": "certainty", "hedges": "hedges", "zukunft": "future", "finish": "finish words",
           "gegner_anteil": "opponent focus", "nrc_fear": "fear (NRC)", "nrc_joy": "joy (NRC)", "vader": "sentiment (VADER)",
           "nrc_anger": "anger (NRC)", "ich": "I-words", "wir": "we-words", "woerter": "length (words)",
           "gewissheit x quote": r"certainty $\times$ odds", "1 Wortlisten": "stage 1 word lists", "2 TF-IDF": "stage 2 TF-IDF", "3 Embeddings": "stage 3 embeddings", "4 LLM": "stage 4 LLM"}
TEXT = {"ganzes Interview": "interview", "erste Antwort": "first answer", "erste Antwort vs. ganzes Interview": "first vs. full"}
STUFE = {"0 Quote": "0 Odds only", "1 Wortlisten": "1 Word lists", "2 TF-IDF": "2 TF-IDF", "3 Embeddings": "3 Embeddings",
         "4 LLM": "4 LLM (zero-shot)"}


def zahl(x, nk=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:.{nk}f}"


def pwert(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def schreibe(name, kopf, zeilen, ausrichtung, caption, label, notiz=""):
    # einfache booktabs-Tabelle als eigene Datei, im Paper mit \input{tables/<name>} einbinden
    text = [r"\begin{table}[htb]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
            rf"\begin{{tabular}}{{{ausrichtung}}}", r"\toprule", " & ".join(kopf) + r" \\", r"\midrule"]
    # echtes Minuszeichen statt Bindestrich vor Zahlen ("--" für leere Zellen bleibt)
    minus = lambda z: re.sub(r"(?<![-\w$])-(?=\d)", "$-$", str(z))
    text += [" & ".join(minus(z) for z in zeile) + r" \\" for zeile in zeilen]
    text += [r"\bottomrule", r"\end{tabular}"]
    if notiz:
        text.append(rf"\par\smallskip\scriptsize {notiz}")
    text.append(r"\end{table}")
    (TAB / f"{name}.tex").write_text("\n".join(text) + "\n", encoding="utf-8")


# ---------- Tabelle: Filterschritte ----------
filt = pd.read_csv(DATEN / "filter.csv")
englisch = ["Fights with pre-fight odds (2016--2026)", "Media-day video for both fighters",
            "Both corners confirmed by hand", "Transcribed, checked, corrected",
            "With a winner = analysis sample"]
schreibe("tab_filter", ["Filter step", "Fights", "Fighters"],
         [[englisch[i], f"{z.kaempfe:,}", f"{z.kaempfer:,}"] for i, z in enumerate(filt.itertuples())], "lrr",
         "Sample construction after each filter step", "tab:filter")

# ---------- Tabelle: Hypothesen (kompakt: eine Zeile pro Merkmal, Interview und erste Antwort nebeneinander) ----------
h = pd.read_csv(ERG / "hypothesen.csv")


def effekt(hyp, merkmal, variante):
    # Schätzer mit KI in einer Zelle und p-Wert; bei Sieg als Odds Ratio
    d = h[(h.hypothese == hyp) & (h.merkmal == merkmal) & (h.variante == variante)]
    if d.empty:
        return "--", "--"
    z = d.iloc[0]
    if z.zielgroesse == "Sieg":
        b, u, o, nk = np.exp(z.b), np.exp(z.ki_unten), np.exp(z.ki_oben), 2
    else:
        b, u, o, nk = z.b, z.ki_unten, z.ki_oben, (3 if hyp == "H3" else 2)
    return f"{b:.{nk}f} [{u:.{nk}f}, {o:.{nk}f}]", pwert(z.p)


zeilen = []
for hyp, merkmal, ziel in [("H1", "gewissheit", "win (OR)"), ("H2", "hedges", "win (OR)"),
                           ("H4", "gewissheit", "trend/round"), ("H4", "hedges", "trend/round"),
                           ("H5", "gegner_anteil", "win (OR)"), ("H6", "gewissheit x quote", "win (OR)"),
                           ("H7", "nrc_fear", "win (OR)"), ("H7", "nrc_joy", "win (OR)")]:
    stern = "*" if hyp in ("H1", "H2", "H4") else ""
    zeilen.append([hyp + stern, MERKMAL[merkmal], ziel, *effekt(hyp, merkmal, "ganzes Interview"),
                   *effekt(hyp, merkmal, "erste Antwort")])
h3, p3 = effekt("H3", "1 Wortlisten", "erste Antwort vs. ganzes Interview")
# H3 vergleicht beide Textvarianten: ein Wert, Spalten "First answer" bewusst leer (Fußnote a)
zeilen.insert(2, ["H3*", "word lists (stage 1)", r"$\Delta$ log-loss$^{a}$", h3, p3, "--", "--"])
q_min = h[h.konfirmatorisch].q.min()
schreibe("tab_hypothesen", ["Hyp.", "Feature", "Outcome", "Interview [95\\% CI]", "$p$", "First answer [95\\% CI]", "$p$"],
         zeilen, "lllllll", "Effects of language features at equal betting odds ($n=275$ fights)", "tab:hypothesen",
         rf"* confirmatory (H4: interview only); smallest Benjamini--Hochberg $q$ over H1--H4 = {q_min:.2f}. OR per SD of the corner difference; "
         r"H4: change of the effect per round (strikes/min). $^{a}$ H3 compares both text variants: log-loss of the first answer minus "
         r"the full interview (positive = first answer predicts worse). H8 and the other stages: Table~\ref{tab:methoden}.")

# ---------- Tabelle: Methodenvergleich ----------
m = pd.read_csv(ERG / "methodenvergleich.csv")
v = pd.read_csv(ERG / "vergleiche.csv")
zeilen = []
for z in m.itertuples():
    vgl = v[(v.vergleich == f"Stufe {z.stufe} vs. 0 Quote") & (v.variante == z.variante)]
    delta = "--" if vgl.empty else f"{vgl.diff_log_loss.iloc[0]:+.4f} [{vgl.ki_unten.iloc[0]:+.4f}, {vgl.ki_oben.iloc[0]:+.4f}]"
    text = "both" if z.stufe == "0 Quote" else TEXT[z.variante]
    if z.stufe == "0 Quote" and z.variante != "ganzes Interview":
        continue  # Stufe 0 nutzt keinen Text, nur einmal zeigen
    zeilen.append([STUFE[z.stufe], text, zahl(z.log_loss, 4), zahl(z.auc, 3), delta, zahl(z.sekunden_pro_kaempfer, 2)])
zeilen.sort(key=lambda r: (r[0] != STUFE["0 Quote"], r[1] != "interview", r[0]))  # Stufe 0 zuerst
schreibe("tab_methoden", ["Stage", "Text", "Log-loss", "AUC", "$\\Delta$ vs. odds [95\\% CI]", "s/text"],
         zeilen, "llrrlr", "Method comparison (10 $\\times$ 5-fold cross-validation, same folds for all stages)",
         "tab:methoden", r"$\Delta>0$: worse than odds only; CI from 1{,}000 bootstrap resamples of fights.")

# ---------- Tabelle: Übereinstimmung und LLM-Prüfung ----------
lab = json.loads((ERG / "labels_uebereinstimmung.json").read_text(encoding="utf-8"))
lk = json.loads((ERG / "lexikon_kappa.json").read_text(encoding="utf-8"))
llm = json.loads((ERG / "llm_pruefung.json").read_text(encoding="utf-8"))
namen = {"Moritz vs. Jonas": "rater 1 vs. rater 2", "Moritz vs. LLM": "rater 1 vs. LLM", "Jonas vs. LLM": "rater 2 vs. LLM",
         "gemeinsame Labels vs. LLM": "consensus vs. LLM"}
zeilen = [["Speaker attribution", "automatic vs. human", "--", "91.2", "0.87"],
          ["Speaker attribution", "human vs. human", "--", "94.6", "0.92"]]
zeilen += [["Confidence (4 classes)", namen[x["vergleich"]], x["faelle"], zahl(x["gleich_%"], 1), zahl(x["kappa"], 2)]
           for x in lab["vergleiche"] if x["vergleich"] != "gemeinsame Labels vs. LLM"]
zeilen += [["Word-list match valid", "rater 1 vs. rater 2", lk["fundstellen"], zahl(lk["uebereinstimmung"] * 100, 1),
            zahl(lk["kappa"], 2)]]
schreibe("tab_agreement", ["Task", "Comparison", "$n$", "Agree \\%", "$\\kappa$"], zeilen, "llrrr",
         "Agreement between humans and automatic methods (Cohen's $\\kappa$)", "tab:agreement")

# ---------- Tabelle: Fehlertypen von Hand ----------
if (ERG / "fehlertypen_hand.csv").exists():
    ft = pd.read_csv(ERG / "fehlertypen_hand.csv")
    TYP = {"kurze / leere Antwort": "Short or empty answer", "Transkript- / Sprecherfehler": "Transcript or speaker error",
           "Überraschung im Kampf": "Upset in the fight", "Trash Talk / Show": "Trash talk / performance",
           "Standardfloskeln": "Stock phrases", "Ironie / Witz": "Irony / joke", "Methode missversteht": "Method misreads text",
           "anderes": "Other"}
    schreibe("tab_fehlertypen", ["Main reason", "Fights", "\\%"],
             [[TYP.get(z.fehlertyp, z.fehlertyp), z.kaempfe, zahl(z._3, 0)] for z in ft.itertuples()], "lrr",
             f"Main error reason in the {int(ft.kaempfe.sum())} worst fights (read by hand)", "tab:fehlertypen")

for alt in ["tab_lexikon_ausdruecke.tex", "tab_lexikon.tex"]:  # Zahlen stehen jetzt im Text, Tabellen entfallen
    (TAB / alt).unlink(missing_ok=True)

# ---------- Grafik: Forest Plot (Odds Ratios) ----------
e = h[(h.zielgroesse == "Sieg") & h.merkmal.isin(["gewissheit", "hedges", "zukunft", "finish", "gegner_anteil", "nrc_fear",
                                                   "nrc_joy", "nrc_anger", "vader", "ich", "wir"])]
merkmale = list(dict.fromkeys(e.merkmal))
fig, ax = plt.subplots(figsize=(5, 3.0))
for k, (variante, farbe, versatz) in enumerate([("ganzes Interview", BLAU, -0.15), ("erste Antwort", ORANGE, 0.15)]):
    d = e[e.variante == variante].set_index("merkmal").reindex(merkmale)
    y = np.arange(len(merkmale)) + versatz
    ax.errorbar(np.exp(d.b), y, xerr=[np.exp(d.b) - np.exp(d.ki_unten), np.exp(d.ki_oben) - np.exp(d.b)], fmt="o",
                color=farbe, ms=4, lw=1.5, capsize=0, label=TEXT[variante])
ax.axvline(1, color=GRAU, lw=1, ls="--")
ax.set_xscale("log")
ax.set_xticks([0.5, 0.75, 1, 1.5, 2])
ax.set_xticklabels(["0.5", "0.75", "1", "1.5", "2"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_yticks(range(len(merkmale)))
ax.set_yticklabels([MERKMAL[x] for x in merkmale])
ax.invert_yaxis()
ax.set_xlabel("Odds ratio per SD at equal odds (95% CI)")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.tight_layout()
fig.savefig(BILD / "fig_forest.pdf")
plt.close(fig)

# ---------- Grafik: Methodenvergleich ----------
d = v[v.frage == "Sprache über die Quote hinaus"].copy()
d["stufe"] = d.vergleich.str.extract(r"Stufe (\d \S+)")[0]
stufen = list(dict.fromkeys(d.stufe))
fig, ax = plt.subplots(figsize=(5, 2.2))
for variante, farbe, versatz in [("ganzes Interview", BLAU, -0.15), ("erste Antwort", ORANGE, 0.15)]:
    x = d[d.variante == variante].set_index("stufe").reindex(stufen)
    y = np.arange(len(stufen)) + versatz
    ax.errorbar(x.diff_log_loss, y, xerr=[x.diff_log_loss - x.ki_unten, x.ki_oben - x.diff_log_loss], fmt="o", color=farbe,
                ms=4, lw=1.5, label=TEXT[variante])
ax.axvline(0, color=GRAU, lw=1, ls="--")
ax.set_yticks(range(len(stufen)))
ax.set_yticklabels([STUFE[s] for s in stufen])
ax.invert_yaxis()
ax.set_xlabel("Change in log-loss vs. odds only (95% CI)\n< 0 = better than odds")
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(BILD / "fig_methoden.pdf")
plt.close(fig)

# ---------- Grafik: Runde für Runde ----------
r = pd.read_csv(ERG / "runden.csv")
fig, achsen = plt.subplots(1, 2, figsize=(5, 2.2), sharey=True)
for ax, merkmal in zip(achsen, ["gewissheit", "hedges"]):
    for variante, farbe, versatz in [("ganzes Interview", BLAU, -0.1), ("erste Antwort", ORANGE, 0.1)]:
        x = r[(r.merkmal == merkmal) & (r.variante == variante) & (r.runde <= 3)]
        ax.errorbar(x.runde + versatz, x.b, yerr=[x.b - x.ki_unten, x.ki_oben - x.b], fmt="o", color=farbe, ms=4, lw=1.5,
                    label=TEXT[variante])
    ax.axhline(0, color=GRAU, lw=1, ls="--")
    ax.set_xticks([1, 2, 3])
    ax.set_xlabel("Round")
    ax.set_title(MERKMAL[merkmal], fontsize=9)
achsen[0].set_ylabel("Strikes/min difference per SD")
achsen[1].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(BILD / "fig_runden.pdf")
plt.close(fig)

# ---------- Grafik: Fightin' Words ----------
fw = pd.read_csv(ERG / "fightin_words.csv")
fw = fw[(fw.vergleich == "Sieger vs. Verlierer") & (fw.variante == "ganzes Interview")]
oben = pd.concat([fw.nsmallest(8, "z"), fw.nlargest(8, "z")]).sort_values("z")
fig, ax = plt.subplots(figsize=(5, 3.0))
ax.barh(oben.wort, oben.z, color=[BLAU if z > 0 else ORANGE for z in oben.z], height=0.7)
for grenze in (-1.96, 1.96):
    ax.axvline(grenze, color=GRAU, lw=1, ls="--")
ax.set_xlabel("z-score of log-odds ratio (> 0: winners, < 0: losers); dashed: |z| = 1.96")
fig.tight_layout()
fig.savefig(BILD / "fig_fightin_words.pdf")
plt.close(fig)

# ---------- Grafik: Kalibrierung der Quoten (englische Version der EDA-Grafik) ----------
tabelle = pd.read_csv(DATEN / "analysetabelle.csv")
tabelle = tabelle[tabelle.wertbar.astype(bool)]
tabelle["klasse"] = pd.cut(tabelle.p_quote, bins=np.linspace(0, 1, 11))
kal = tabelle.groupby("klasse", observed=True).agg(p=("p_quote", "mean"), sieg=("sieg", "mean"), n=("sieg", "size"))
fig, ax = plt.subplots(figsize=(3.4, 2.6))
ax.plot([0, 1], [0, 1], color=GRAU, lw=1, ls="--", label="perfectly calibrated")
ax.plot(kal.p, kal.sieg, "o-", color=BLAU, ms=4, lw=1.5, label=f"odds ({len(tabelle)} fighters)")
ax.set_xlabel("Win probability from odds (bins of 0.1)")
ax.set_ylabel("Observed win rate")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(BILD / "fig_kalibrierung.pdf")
plt.close(fig)
for alt in ["eda_kalibrierung.png", "eda_woerter.png"]:  # alte deutsche EDA-Bilder nicht mehr nötig
    (BILD / alt).unlink(missing_ok=True)

print("Tabellen:", sorted(p.name for p in TAB.glob("*.tex")))
print("Grafiken:", sorted(p.name for p in BILD.iterdir()))
