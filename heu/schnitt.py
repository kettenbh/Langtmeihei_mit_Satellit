"""Schnitterkennung über die obere Hüllkurve (nach SatGrass: Watzig et al. 2023, Dujakovic et al. 2025).

Idee: Eine iterativ an die *oberen* Messwerte angepasste Whittaker-Kurve beschreibt die Wiese "ungemäht".
Eine Aufnahme deutlich unter dieser Kurve ist ein Schnittkandidat. Das erkennt auch kleine NDVI-Abfälle
(0,05–0,15, grüne Stoppel), weil nicht zwei einzelne Aufnahmen verglichen werden, sondern die Messung mit
einer Kurve aus allen Aufnahmen der Saison.

Abweichungen von SatGrass (siehe docs/PLAN_schnitterkennung.md):
  - zweiter Kanal LAI (SNAP-Netz), relatives Residuum; SatGrass nutzt nur NDVI;
  - Schwelle max(0,061; k·σ) mit σ = Rauschen des Feldes aus Nachbardifferenzen;
  - Wolken/Dunst nur über Regeln (NDVI < 0,25, Rückkehr zur Kurve), kein trainierter Klassifikator;
  - Sentinel-1 nur als Zusatzinformation (ΔVH im Schnittfenster). Optional Schnitthypothesen in S2-Lücken,
    standardmäßig aus, weil VH auf unseren Feldern nicht verlässlich auf Schnitte reagiert.

Gradtage: GDD = max(0, (Tmax + Tmin)/2 − 2 °C) ab 1.1.; der 1. Schnitt wird ab GDD 330 angenommen,
jeder weitere, wenn seit dem letzten Schnitt 330 − 10·k Gradtage vergangen sind (k = Zahl bisheriger
Schnitte im Jahr). Ohne Wetter gilt ersatzweise: ab April, Mindestabstand 25 Tage.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import solveh_banded


# ---------------------------------------------------------------------------
# Konfiguration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SchnittKonfig:
    # Werte aus der Parametersuche (scripts/schnitt_eval.py --suche, 30.12.2026); SatGrass-Startwerte in Klammern
    lam: float = 1000.0               # Whittaker-Glättung auf dem Tagesraster (30)
    n_iter: int = 5                   # Iterationen der oberen Hüllkurve
    gewicht_unten: float = 0.1        # Gewicht für Messungen unter der Kurve (0,05)
    schwelle: float = 0.08            # NDVI-Residuum (SatGrass: 0,061; bei unserem Rauschen zu viele Fehlalarme)
    k_sigma: float = 0.0              # Schwelle mindestens k·σ_Feld (0 = aus; brachte in der Suche nichts)
    lai_rel: float = 0.45             # relatives LAI-Residuum (0,30)
    lai_min_huelle: float = 1.5       # LAI-Kanal nur, wenn die Kurve mindestens so hoch liegt
    lai_ndvi_min: float = 0.0         # NDVI-Residuum, das der LAI-Kanal mindestens braucht (0,03)
    stark_faktor: float = 2.0         # NDVI-Residuum ≥ Faktor·Schwelle genügt allein
    min_ndvi: float = 0.25            # tiefer = Dunst/Umbruch, keine Schnittaufnahme
    rebound_tage: int = 12            # Dunsttest: Rückkehr zur Kurve innerhalb dieser Frist
    max_luecke_tage: int = 40         # breiteres Fenster -> art "unsicher"
    gdd_basis: float = 2.0
    gdd_schwelle: float = 330.0
    gdd_schritt: float = 10.0
    ersatz_abstand_tage: int = 25     # ohne Wetter
    s1_bestaetigung_db: float = -1.0  # ΔVH im Fenster, ab dem S1 den Schnitt bestätigt
    s1_hypothesen: bool = False       # Schnitthypothesen in S2-Lücken aus S1
    s1_luecke_tage: int = 10
    s1_hyp_vh_db: float = -1.5
    s1_hyp_ratio_db: float = -0.8


KONFIG = SchnittKonfig()


# ---------------------------------------------------------------------------
# Whittaker
# ---------------------------------------------------------------------------
def whittaker(y: np.ndarray, w: np.ndarray, lam: float) -> np.ndarray:
    """Whittaker-Glätter 2. Ordnung: min Σ w (y − z)² + λ Σ (Δ²z)². y, w auf Tagesraster, w = 0 = Lücke.

    Löst (W + λ·DᵀD) z = W·y als symmetrisches Bandsystem (Bandbreite 2)."""
    y = np.nan_to_num(np.asarray(y, dtype=float))
    w = np.asarray(w, dtype=float)
    n = len(y)
    if n < 3:
        return y.copy()
    d0 = np.full(n, 6.0)
    d0[[0, -1]] = 1.0
    d0[[1, -2]] = 5.0
    d1 = np.full(n - 1, -4.0)
    d1[[0, -1]] = -2.0
    d2 = np.ones(n - 2)
    ab = np.zeros((3, n))
    ab[0, 2:] = lam * d2
    ab[1, 1:] = lam * d1
    ab[2, :] = lam * d0 + w
    return solveh_banded(ab, w * y)


def huellkurve(tage: np.ndarray, werte: np.ndarray, n_tage: int, lam: float = 30.0, n_iter: int = 5,
               gewicht_unten: float = 0.05) -> np.ndarray:
    """Obere Hüllkurve auf dem Tagesraster 0..n_tage−1 aus Messungen (tage, werte).

    Runde 1 gewichtet alle Messungen gleich, danach bekommen Messungen unter der Kurve nur noch
    `gewicht_unten`: Schnitte und Dunst ziehen die Kurve kaum herunter, die Kurve folgt den Hochs."""
    y = np.zeros(n_tage)
    w0 = np.zeros(n_tage)
    y[tage] = werte
    w0[tage] = 1.0
    w = w0.copy()
    z = whittaker(y, w, lam)
    for _ in range(n_iter):
        unten = (w0 > 0) & (z > y)
        w = np.where(unten, gewicht_unten, w0)
        z = whittaker(y, w, lam)
    return z


def rauschen(werte: np.ndarray, tage: np.ndarray, max_abstand: int = 10) -> float:
    """Robustes Messrauschen σ aus Differenzen benachbarter Aufnahmen (≤ max_abstand Tage):
    σ ≈ 1,4826·MAD(Δ)/√2. Schnitte sind selten und fallen beim Median kaum ins Gewicht."""
    d = np.diff(werte)[np.diff(tage) <= max_abstand]
    if len(d) < 5:
        return np.nan
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))


# ---------------------------------------------------------------------------
# Gradtage
# ---------------------------------------------------------------------------
def gdd_kumuliert(wetter: pd.DataFrame | None, jahr: int, basis: float = 2.0) -> pd.Series | None:
    """Kumulierte Gradtage ab 1.1. des Jahres (Index = Datum). None ohne Wetter für Januar bis Oktober."""
    if wetter is None or len(wetter) == 0:
        return None
    d = wetter[wetter.index.year == jahr]
    if len(d) < 300 and not (len(d) and d.index.max().month >= 10):
        return None
    if {"tmax", "tmin"} <= set(d.columns):
        tm = (d["tmax"] + d["tmin"]) / 2
    elif "tmean" in d:
        tm = d["tmean"]
    else:
        return None
    return (tm - basis).clip(lower=0).fillna(0).cumsum()


def _gdd_zwischen(g: pd.Series, a: pd.Timestamp | None, b: pd.Timestamp) -> float:
    gb = g.asof(b)
    ga = 0.0 if a is None else g.asof(a)
    return float(gb - (0.0 if pd.isna(ga) else ga))


# ---------------------------------------------------------------------------
# Sentinel-1
# ---------------------------------------------------------------------------
def s1_taeglich(s1: pd.DataFrame | None, jahr: int, wetter: pd.DataFrame | None = None,
                regen_mm: float = 2.0) -> pd.DataFrame | None:
    """VH, VV, VH−VV (dB) auf Tagesraster, Whittaker λ = 1 (wie Dujakovic et al.). Szenen mit Regen
    (≥ regen_mm am Tag oder Vortag) werden ausgelassen, weil nasse Blätter und Boden die Rückstreuung heben."""
    if s1 is None or len(s1) == 0 or not {"vh_db", "vv_db"} <= set(s1.columns):
        return None
    d = s1[s1.index.year == jahr][["vh_db", "vv_db"]].dropna()
    if wetter is not None and "rain" in wetter:
        r = wetter["rain"]
        nass = (r.reindex(d.index).fillna(0) >= regen_mm) | \
               (r.reindex(d.index - pd.Timedelta(days=1)).fillna(0).to_numpy() >= regen_mm)
        d = d[~np.asarray(nass)]
    if len(d) < 6:
        return None
    idx = pd.date_range(f"{jahr}-01-01", f"{jahr}-12-31", freq="D")
    t = (d.index.normalize() - idx[0]).days.to_numpy()
    out = {}
    for name, col in (("vh", d["vh_db"]), ("vv", d["vv_db"]), ("ratio", d["vh_db"] - d["vv_db"])):
        y = np.zeros(len(idx))
        w = np.zeros(len(idx))
        y[t] = col.to_numpy()
        w[t] = 1.0
        out[name] = whittaker(y, w, 1.0)
    df = pd.DataFrame(out, index=idx)
    df = df[(df.index >= d.index.min()) & (df.index <= d.index.max())]
    return df


def s1_delta(s1d: pd.DataFrame | None, frueh: pd.Timestamp, spaet: pd.Timestamp, tage: int = 10) -> tuple:
    """(ΔVH, ΔVH−VV) = Mittel nach dem Fenster − Mittel davor (je `tage` Tage)."""
    if s1d is None:
        return np.nan, np.nan
    vor = s1d.loc[frueh - pd.Timedelta(days=tage): frueh]
    nach = s1d.loc[spaet: spaet + pd.Timedelta(days=tage)]
    if len(vor) < 3 or len(nach) < 3:
        return np.nan, np.nan
    return float(nach["vh"].mean() - vor["vh"].mean()), float(nach["ratio"].mean() - vor["ratio"].mean())


# ---------------------------------------------------------------------------
# Erkennung
# ---------------------------------------------------------------------------
def _jahr_kandidaten(cj: pd.DataFrame, cfg: SchnittKonfig, sigma: float) -> tuple[list[dict], dict]:
    """Hüllkurven und Ereignisse (zusammenhängende Kandidaten-Aufnahmen) eines Jahres."""
    jahr = cj.index[0].year
    t0 = pd.Timestamp(f"{jahr}-01-01")
    n = 366 if pd.Timestamp(f"{jahr}-12-31").day_of_year == 366 else 365
    tage = (cj.index.normalize() - t0).days.to_numpy()
    nd = cj["ndvi"].to_numpy(float)
    z_nd = huellkurve(tage, nd, n, cfg.lam, cfg.n_iter, cfg.gewicht_unten)
    r_nd = z_nd[tage] - nd
    hat_lai = "lai" in cj and cj["lai"].notna().all()
    if hat_lai:
        la = cj["lai"].to_numpy(float)
        z_la = huellkurve(tage, la, n, cfg.lam, cfg.n_iter, cfg.gewicht_unten)
        zl = np.maximum(z_la[tage], 1e-6)
        r_la = (zl - la) / zl
    else:
        la = np.full(len(cj), np.nan)
        z_la = np.full(n, np.nan)
        zl = np.full(len(cj), np.nan)
        r_la = np.full(len(cj), np.nan)
    thr = max(cfg.schwelle, cfg.k_sigma * sigma) if np.isfinite(sigma) else cfg.schwelle
    krit = []
    for i in range(len(cj)):
        k = None
        if hat_lai and zl[i] >= cfg.lai_min_huelle and r_la[i] >= cfg.lai_rel and r_nd[i] >= cfg.lai_ndvi_min:
            k = "Hüllkurve LAI"
        elif r_nd[i] >= cfg.stark_faktor * thr:
            k = "Hüllkurve stark"
        elif r_nd[i] >= thr and (not hat_lai or r_la[i] > 0):
            k = "Hüllkurve NDVI"
        krit.append(k)
    kand = np.array([k is not None for k in krit])
    datum = list(cj.index.normalize())

    # Ereignisse: Läufe von Kandidaten; neuer Schnitt im Lauf, wenn das Residuum nach einem Rückgang
    # wieder um mindestens die Schwelle steigt (Nachwuchs, dann erneuter Einbruch)
    laeufe, cur = [], []
    spitze = tal = 0.0
    for i in range(len(cj)):
        if kand[i]:
            if cur and r_nd[i] - tal >= thr and spitze - tal >= 0.5 * thr:
                laeufe.append(cur)
                cur = []
            if not cur:
                spitze = tal = r_nd[i]
            elif r_nd[i] > spitze and tal == spitze:
                spitze = tal = r_nd[i]
            else:
                tal = min(tal, r_nd[i])
            cur.append(i)
        elif cur:
            laeufe.append(cur)
            cur = []
    if cur:
        laeufe.append(cur)

    ereignisse = []
    for lauf in laeufe:
        i0, i_end = lauf[0], lauf[-1]
        # Dunst: einzelne Aufnahme, die nächste klare kehrt rasch zur Kurve zurück
        if len(lauf) == 1 and i_end + 1 < len(cj) and (datum[i_end + 1] - datum[i0]).days <= cfg.rebound_tage:
            j = i_end + 1
            nd_back = r_nd[j] < 0.5 * thr
            la_back = (not hat_lai) or la[j] >= 0.9 * zl[j]
            if nd_back and la_back:
                continue
        # frueh: letzte Aufnahme davor, die noch auf der Kurve liegt (halbe Schwelle). Ein Einbruch, der sich
        # über mehrere Aufnahmen hinzieht (Mähen, Heu liegt, Abfahren), beginnt so am letzten "Hoch".
        vorher = i0 - 1
        while vorher > 0 and not kand[vorher] and (r_nd[vorher] >= 0.5 * thr or
                                                   (hat_lai and r_la[vorher] >= 0.5 * cfg.lai_rel)):
            vorher -= 1
        spaet = datum[i0]
        frueh = datum[vorher] if vorher >= 0 else spaet - pd.Timedelta(days=cfg.max_luecke_tage + 1)
        staerke = max(max(r_nd[j] for j in lauf) / thr,
                      (max(r_la[j] for j in lauf) / cfg.lai_rel) if hat_lai else 0.0)
        i_min = min(lauf, key=lambda j: nd[j])
        ereignisse.append({
            "frueh": frueh, "spaet": spaet, "datum": (frueh + (spaet - frueh) / 2).normalize(),
            "ndvi_vor": round(float(z_nd[tage[i0]]), 3), "ndvi_nach": round(float(nd[i_min]), 3),
            "lai_vor": round(float(z_la[tage[i0]]), 2) if hat_lai else np.nan,
            "lai_nach": round(float(np.nanmin(la[lauf])), 2) if hat_lai else np.nan,
            "residuum_ndvi": round(float(max(r_nd[j] for j in lauf)), 3),
            "residuum_lai": round(float(max(r_la[j] for j in lauf)), 3) if hat_lai else np.nan,
            "kriterium": krit[max(lauf, key=lambda j: r_nd[j])] or krit[i0],
            "_staerke": staerke,
        })
    kurven = {"t0": t0, "ndvi": z_nd, "lai": z_la, "schwelle": thr}
    return ereignisse, kurven


def _gate(ereignisse: list[dict], g: pd.Series | None, cfg: SchnittKonfig) -> list[dict]:
    """Gradtag-Regel (bzw. Kalender-Ersatz) in zeitlicher Reihenfolge; bei Konflikt gewinnt das stärkere."""
    ok: list[dict] = []

    def passt(e, vorher):
        if g is None:
            if e["spaet"].month < 4:
                return False
            return vorher is None or (e["datum"] - vorher["datum"]).days >= cfg.ersatz_abstand_tage
        soll = cfg.gdd_schwelle - cfg.gdd_schritt * len(ok)
        return _gdd_zwischen(g, None if vorher is None else vorher["datum"], e["spaet"]) >= soll

    for e in sorted(ereignisse, key=lambda x: x["spaet"]):
        while True:
            vorher = ok[-1] if ok else None
            if passt(e, vorher):
                e["gdd"] = round(_gdd_zwischen(g, None if vorher is None else vorher["datum"], e["spaet"]), 0) \
                    if g is not None else np.nan
                ok.append(e)
                break
            if vorher is not None and e["_staerke"] > vorher["_staerke"]:
                ok.pop()                         # stärkeres Ereignis ersetzt das vorige, neu prüfen
                continue
            break
    return ok


def erkenne(s2: pd.DataFrame, s1: pd.DataFrame | None, wetter: pd.DataFrame | None, jahre_gruenland,
            min_clear: float, cfg: SchnittKonfig = KONFIG, kurven_out: dict | None = None) -> list[dict]:
    """Schnitte aller Grünlandjahre. Gibt Zeilen (dict) zurück; satellite.detect_cuts macht die Tabelle."""
    c = s2[(s2["clear"] >= min_clear) & s2["ndvi"].notna() & (s2["ndvi"] >= cfg.min_ndvi)]
    c = c[(c.index.month >= 3) & (c.index.month <= 11)]
    c = c[~c.index.normalize().duplicated(keep="last")]
    sv = c[(c.index.month >= 4) & (c.index.month <= 10)]
    sigma = rauschen(sv["ndvi"].to_numpy(float), (sv.index - sv.index[0]).days.to_numpy()) if len(sv) else np.nan
    rows = []
    for jahr in sorted(set(c.index.year)):
        if jahr not in jahre_gruenland:
            continue
        cj = c[c.index.year == jahr]
        if len(cj) < 4:
            continue
        ereignisse, kurven = _jahr_kandidaten(cj, cfg, sigma)
        if kurven_out is not None:
            kurven_out[int(jahr)] = kurven
        ereignisse = [e for e in ereignisse if 4 <= e["spaet"].month <= 10]
        g = gdd_kumuliert(wetter, int(jahr), cfg.gdd_basis)
        ok = _gate(ereignisse, g, cfg)
        s1d = s1_taeglich(s1, int(jahr), wetter)
        for e in ok:
            luecke = (e["spaet"] - e["frueh"]).days
            e["unsicherheit_tage"] = luecke / 2
            e["art"] = "unsicher" if luecke > cfg.max_luecke_tage else "erkannt"
            dvh, drat = s1_delta(s1d, e["frueh"], e["spaet"])
            e["s1_delta_vh"] = round(dvh, 2) if np.isfinite(dvh) else np.nan
            e["s1_bestaetigt"] = None if not np.isfinite(dvh) else bool(dvh <= cfg.s1_bestaetigung_db)
        if cfg.s1_hypothesen and s1d is not None:
            ok += _s1_hypothesen(cj, ok, s1d, g, cfg)
        rows += ok
    return rows


def _s1_hypothesen(cj: pd.DataFrame, ok: list[dict], s1d: pd.DataFrame, g, cfg: SchnittKonfig) -> list[dict]:
    """Vermutete Schnitte in S2-Lücken ≥ s1_luecke_tage, in denen VH und VH−VV deutlich fallen."""
    out = []
    d = list(cj.index.normalize())
    for a, b in zip(d[:-1], d[1:]):
        if (b - a).days < cfg.s1_luecke_tage or not (4 <= b.month <= 10):
            continue
        if any(e["frueh"] <= b and e["spaet"] >= a for e in ok):
            continue
        best = None
        for t in pd.date_range(a + pd.Timedelta(days=3), b - pd.Timedelta(days=3)):
            dvh, drat = s1_delta(s1d, t, t, tage=7)
            if np.isfinite(dvh) and dvh <= cfg.s1_hyp_vh_db and drat <= cfg.s1_hyp_ratio_db:
                if best is None or dvh < best[1]:
                    best = (t, dvh)
        if best is None:
            continue
        t, dvh = best
        vor = [e for e in ok if e["datum"] < t]
        if g is not None:
            soll = cfg.gdd_schwelle - cfg.gdd_schritt * len(vor)
            if _gdd_zwischen(g, vor[-1]["datum"] if vor else None, t) < soll:
                continue
        fr, sp = max(a, t - pd.Timedelta(days=6)), min(b, t + pd.Timedelta(days=6))
        out.append({"frueh": fr, "spaet": sp, "datum": t, "ndvi_vor": np.nan, "ndvi_nach": np.nan,
                    "lai_vor": np.nan, "lai_nach": np.nan, "residuum_ndvi": np.nan, "residuum_lai": np.nan,
                    "kriterium": "S1 (Hypothese)", "_staerke": 0.0, "gdd": np.nan,
                    "unsicherheit_tage": (sp - fr).days / 2, "art": "hypothese",
                    "s1_delta_vh": round(dvh, 2), "s1_bestaetigt": True})
    return out


def huellkurven_tabelle(s2: pd.DataFrame, jahre_gruenland, min_clear: float,
                        cfg: SchnittKonfig = KONFIG) -> pd.DataFrame:
    """Hüllkurven (NDVI, LAI) und Schwelle als Tagesreihe für Grafiken."""
    kurven: dict = {}
    erkenne(s2, None, None, jahre_gruenland, min_clear, cfg, kurven_out=kurven)
    parts = []
    for jahr, k in kurven.items():
        idx = pd.date_range(k["t0"], periods=len(k["ndvi"]), freq="D")
        parts.append(pd.DataFrame({"ndvi_huelle": k["ndvi"], "lai_huelle": k["lai"],
                                   "ndvi_schwelle": k["ndvi"] - k["schwelle"]}, index=idx))
    if not parts:
        return pd.DataFrame(columns=["ndvi_huelle", "lai_huelle", "ndvi_schwelle"])
    df = pd.concat(parts)
    return df[(df.index.month >= 3) & (df.index.month <= 11)]
