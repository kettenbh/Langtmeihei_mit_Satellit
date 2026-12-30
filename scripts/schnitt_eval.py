"""Schnitterkennung gegen bekannte Schnitttage prüfen (synthetisch, ohne Internet).

    python scripts/schnitt_eval.py                 # Vergleich der Methoden
    python scripts/schnitt_eval.py --alt PFAD.py   # zusätzlich eine alte satellite.py zum Vergleich
    python scripts/schnitt_eval.py --suche         # Parametersuche der Hüllkurve (Such- und Prüf-Seeds)

Wahrheit: ModVege mit Schnittregel auf synthetischem Wetter (2017–2025, mehrere Seeds). Daraus eine
S2-ähnliche Reihe: Überflug alle 5 Tage, 55 % bewölkt, NDVI = 0,91 − 0,70·exp(−0,96·LAI) + N(0; 0,035)
(an 406 klaren Aufnahmen von Wiese Ost und West angepasst, Reststreuung 0,038),
LAI mit 25 % relativem Fehler, 5 % der klaren Aufnahmen als unerkannter Dunst (NDVI −0,15…−0,45).
Zwei Wolkenmodelle: "zufällig" (jeder Überflug unabhängig) und "gehäuft" (Markov-Kette, P(bewölkt nach
bewölkt) = 0,75, Schlechtwetterphasen von mehreren Wochen wie in echten Reihen).

Zwei Zählweisen für einen Treffer:
  ±10   erkannter Schnitt höchstens 10 Tage neben einem wahren (bisher);
  −3/+20 erkannt zwischen 3 Tagen vor und 20 Tagen nach dem wahren (wie SatGrass, Dujakovic et al. 2025).
"""
import datetime as dt
import importlib.util
import itertools
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HEU_SYNTHETIC", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from heu import satellite as SAT  # noqa: E402
from heu import schnitt as SCH  # noqa: E402
from heu import zwilling as Z  # noqa: E402
from heu.config import ANNAHMEN as A  # noqa: E402
from heu.model import ModVegeParams  # noqa: E402
from heu.weather import synthetic_weather, year_arrays  # noqa: E402

TOLERANZEN = {"±10": (-10, 10), "−3/+20": (-3, 20)}
WOLKEN = {"zufällig": 0.0, "gehäuft": 0.75}


def bewerte(detect, faelle, tol=(-10, 10)):
    """Treffer, Fehlalarme, verpasste, F-Score, mittlerer Betrag und mittlere Abweichung (erkannt − wahr)."""
    tp = fp = fn = 0
    fehler = []
    for s2, wahr, wetter in faelle:
        cuts = detect(s2, wetter)
        erk = sorted(int(d.day_of_year) - 1 for d in cuts["datum"]) if len(cuts) else []
        wahr = [t for t in wahr if 90 <= t <= 305]          # April bis Oktober
        frei = list(wahr)
        for e in erk:
            kand = [t for t in frei if tol[0] <= e - t <= tol[1]]
            if kand:
                m = min(kand, key=lambda t: abs(t - e))
                tp += 1
                fehler.append(e - m)
                frei.remove(m)
            else:
                fp += 1
        fn += len(frei)
    rec = tp / max(1, tp + fn)
    prec = tp / max(1, tp + fp)
    f1 = 2 * rec * prec / max(1e-9, rec + prec)
    fe = np.array(fehler, dtype=float)
    return {"tp": tp, "fp": fp, "fn": fn, "rec": rec, "prec": prec, "f1": f1,
            "mae": float(np.mean(np.abs(fe))) if len(fe) else np.nan, "me": float(np.mean(fe)) if len(fe) else np.nan}


def faelle_bauen(seeds, persistenz: float):
    df = synthetic_weather(2015, dt.date(2025, 12, 31), seed=11)
    p = ModVegeParams(NI=0.70, WHC=A.nutzbare_feldkapazitaet_mm)
    faelle = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for jahr in range(2017, 2026):
            w = year_arrays(df, jahr)
            pw = Z.wahre_parameter(p, NI=float(rng.uniform(0.55, 0.85)))
            wahr = Z.wahrheit(w, pw, A)
            s2 = Z.synthetische_s2_reihe(wahr.trace["lai"][:, 0], jahr, rng, wolken_persistenz=persistenz)
            faelle.append((s2, wahr.schnitt_tage, df[df.index.year == jahr]))
    return faelle


def varianten(alt=None, cfg=None):
    v = [("hoch_tief", lambda s2, w: SAT.detect_cuts(s2, methode="hoch_tief")),
         ("hülle", lambda s2, w: SAT.detect_cuts(s2, methode="huelle", cfg=cfg)),
         ("hülle+GDD", lambda s2, w: SAT.detect_cuts(s2, wetter=w, methode="huelle", cfg=cfg))]
    if alt is not None:
        v.insert(0, ("alt", lambda s2, w: alt.detect_cuts(s2)))
    return v


def tabelle(faelle, var):
    print(f"{'':11} {'Zählung':7} {'Treffer':>7} {'Fehlal.':>7} {'verpasst':>8} {'Trefferq.':>9} "
          f"{'Präzision':>9} {'F-Score':>7} {'Ø|Abw.|':>7} {'Ø Abw.':>6}")
    for name, det in var:
        for tn, tol in TOLERANZEN.items():
            r = bewerte(det, faelle, tol)
            print(f"{name:11} {tn:7} {r['tp']:>7} {r['fp']:>7} {r['fn']:>8} {r['rec']:>9.0%} {r['prec']:>9.0%} "
                  f"{r['f1']:>7.2f} {r['mae']:>7.1f} {r['me']:>+6.1f}")


def suche(such_seeds, pruef_seeds):
    """Gitter über die wichtigsten Parameter, bewertet mit F-Score (Mittel beider Zählweisen, gehäufte
    Wolken). Bestes Gitter auf den Such-Seeds, Bericht auf den Prüf-Seeds."""
    such = faelle_bauen(such_seeds, WOLKEN["gehäuft"])
    pruef = faelle_bauen(pruef_seeds, WOLKEN["gehäuft"])
    gitter = {"lam": [30, 100, 300, 1000, 3000], "gewicht_unten": [0.02, 0.1],
              "schwelle": [0.045, 0.061, 0.08], "lai_rel": [0.25, 0.35, 0.45], "lai_ndvi_min": [0.0, 0.03]}
    namen = list(gitter)
    erg = []
    for werte in itertools.product(*gitter.values()):
        cfg = replace(SCH.KONFIG, **dict(zip(namen, werte)))
        det = lambda s2, w, c=cfg: SAT.detect_cuts(s2, wetter=w, methode="huelle", cfg=c)  # noqa: E731
        f = np.mean([bewerte(det, such, tol)["f1"] for tol in TOLERANZEN.values()])
        erg.append((f, dict(zip(namen, werte))))
    erg.sort(key=lambda x: -x[0])
    print("Beste 8 auf den Such-Seeds (F-Score, Mittel beider Zählweisen):")
    for f, p in erg[:8]:
        print(f"  {f:.3f}  {p}")
    print(f"\nStandard: {SCH.KONFIG}")
    for titel, cfg in (("Standard", SCH.KONFIG), ("Bestes Gitter", replace(SCH.KONFIG, **erg[0][1]))):
        print(f"\nPrüf-Seeds, {titel}:")
        tabelle(pruef, varianten(cfg=cfg)[1:] if titel != "Standard" else varianten(cfg=cfg))


def main():
    alt = None
    if "--alt" in sys.argv:
        spec = importlib.util.spec_from_file_location("heu._sat_alt", sys.argv[sys.argv.index("--alt") + 1])
        alt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(alt)
    if "--suche" in sys.argv:
        suche(range(0, 6), range(6, 12))
        return
    for wname, q in WOLKEN.items():
        faelle = faelle_bauen(range(8), q)
        n_wahr = sum(len([t for t in w if 90 <= t <= 305]) for _, w, _ in faelle)
        n_obs = np.mean([((s2.index.month >= 4) & (s2.index.month <= 10)).sum() for s2, _, _ in faelle])
        print(f"\nWolken {wname}: {len(faelle)} Jahre, {n_wahr} wahre Schnitte (April–Oktober), "
              f"Ø {n_obs:.0f} klare Aufnahmen April–Oktober")
        tabelle(faelle, varianten(alt))


if __name__ == "__main__":
    main()
