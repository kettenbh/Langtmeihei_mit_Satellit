"""Hüllkurven-Schnitterkennung (heu/schnitt.py)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from heu import satellite as SAT  # noqa: E402
from heu import schnitt as SCH  # noqa: E402


def _s2(ndvi, start="2024-04-01", step=5, lai=None):
    idx = pd.date_range(start, periods=len(ndvi), freq=f"{step}D")
    df = pd.DataFrame({"ndvi": ndvi, "clear": np.ones(len(ndvi))}, index=idx)
    if lai is not None:
        df["lai"] = lai
    return df


def _wetter(jahr=2024, tmean=12.0):
    idx = pd.date_range(f"{jahr}-01-01", f"{jahr}-12-31", freq="D")
    return pd.DataFrame({"tmax": tmean + 5, "tmin": tmean - 5, "rain": 0.0}, index=idx)


def test_whittaker_konstante_und_luecke():
    y = np.full(50, 0.8)
    w = np.ones(50)
    w[10:30] = 0
    np.testing.assert_allclose(SCH.whittaker(y, w, 100.0), 0.8, atol=1e-9)
    lin = np.linspace(0, 1, 50)                    # Gerade wird über eine Lücke exakt überbrückt
    np.testing.assert_allclose(SCH.whittaker(lin, w, 1000.0), lin, atol=1e-6)


def test_huellkurve_bleibt_oben():
    tage = np.arange(0, 100, 5)
    werte = np.full(len(tage), 0.9)
    werte[10] = 0.6                                # einzelner Einbruch
    z = SCH.huellkurve(tage, werte, 100, lam=1000, n_iter=5, gewicht_unten=0.1)
    assert z[tage[10]] > 0.85
    assert z[tage[10]] - werte[10] > 0.2


def test_kleiner_abfall_wird_erkannt():
    """NDVI fällt nur um 0,1 (grüne Stoppel), LAI deutlich: Hüllkurve erkennt den Schnitt."""
    nd = [0.86, 0.88, 0.90, 0.90, 0.91, 0.80, 0.84, 0.88, 0.90, 0.90, 0.91]
    lai = [3.0, 3.5, 4.0, 4.5, 5.0, 1.5, 2.2, 3.0, 3.6, 4.0, 4.4]
    cuts = SAT.detect_cuts(_s2(nd, start="2024-05-01", lai=lai), methode="huelle")
    assert len(cuts) == 1
    assert cuts["frueh"].iloc[0] == pd.Timestamp("2024-05-21") and cuts["spaet"].iloc[0] == pd.Timestamp("2024-05-26")
    assert cuts["art"].iloc[0] == "erkannt" and list(cuts.columns) == SAT.SCHNITT_SPALTEN


def test_gradtage_sperren_zu_fruehen_schnitt():
    nd = [0.86, 0.88, 0.90, 0.90, 0.91, 0.70, 0.80, 0.88, 0.90, 0.90]
    lai = [3.0, 3.5, 4.0, 4.5, 5.0, 1.2, 2.2, 3.0, 3.6, 4.0]
    s2 = _s2(nd, start="2024-04-01", lai=lai)       # Einbruch am 26.4.
    assert len(SAT.detect_cuts(s2, methode="huelle", wetter=_wetter(tmean=12.0))) == 1
    assert SAT.detect_cuts(s2, methode="huelle", wetter=_wetter(tmean=0.0)).empty   # kalt: GDD < 330


def test_dunst_mit_rueckkehr_wird_ignoriert():
    nd = [0.85, 0.86, 0.87, 0.55, 0.87, 0.86, 0.87]
    lai = [3.0, 3.2, 3.3, 2.5, 3.4, 3.3, 3.4]
    assert SAT.detect_cuts(_s2(nd, start="2024-05-01", lai=lai), methode="huelle").empty


def test_gdd_kumuliert():
    g = SCH.gdd_kumuliert(_wetter(tmean=12.0), 2024)
    assert g.iloc[0] == 10.0 and g.iloc[-1] == 10.0 * 366
