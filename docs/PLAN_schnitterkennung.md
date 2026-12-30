# Plan: Verbesserte Schnitterkennung (Hüllkurven-Methode nach SatGrass)

Stand: 30.12.2026 · Status: **freigegeben und umgesetzt (AP 1–4), Ergebnis in Abschnitt 9** · AP 5 zurückgestellt.

Grundlage: Code auf Huberts Mac (`~/Desktop/Langt_mei_Hei_app/Langtmeihei_mit_Satellit`, Stand Commit `463079c` plus nicht committete Änderungen vom 30.12.), Recherche zu SatGrass, Fachartikel Dujakovic et al. 2025 (*Remote Sensing Applications: Society and Environment* 37, 101453, CC BY 4.0) und Watzig et al. 2023, auf dem er aufbaut.

---

## 1. Ausgangslage

### 1.1 Was die App heute macht

`heu/satellite.py::detect_cuts()` (Zeile ~494) arbeitet mit **Hoch-Tief-Paaren** auf den klaren Sentinel-2-Aufnahmen (Klar-Anteil ≥ 0,8, April bis Oktober):

- Ein Kandidat ist jedes lokale Tief. Das Hoch ist die Aufnahme mit dem größten LAI in den 40 Tagen davor.
- Ein Schnitt liegt vor, wenn (a) der LAI um mindestens 35 % fällt (am Hoch ≥ 1,5, am Tief ≤ 3,0) und der NDVI gleichzeitig um mindestens 0,04 sinkt, **oder** (b) der NDVI um mindestens 0,20 fällt, **oder** (c) der NDVI um mindestens 0,12 fällt und der LAI dabei sinkt.
- Artefaktfilter: Tief unter NDVI 0,25 wird verworfen. Wird das Hoch innerhalb von 12 Tagen wieder erreicht, gilt der Kandidat als Dunst.
- Mindestabstand fest 25 Tage, Zeitfenster `frueh`/`spaet` aus der NDVI-Spanne.
- Sentinel-1: VH-Abfall ≥ 1 dB gilt als Bestätigung, entscheidet aber nichts.
- Acker- und Umbruchjahre werden über `nutzung_je_jahr()` ausgeschlossen.

Kleine Korrektur zur Kurzfassung im Projekt-Chat: Die Schwelle ist nicht einfach „NDVI-Abfall ab 0,15“. Es gibt drei Kriterien (LAI −35 %, NDVI −0,20, NDVI −0,12 mit sinkendem LAI). Das Grundproblem bleibt aber dasselbe.

**Güte heute** (synthetisch, `scripts/schnitt_eval.py`, Toleranz ±10 Tage): Trefferquote 71 %, Präzision 74 %.

### 1.2 Wo es hakt

1. **Der NDVI fällt nach dem Schnitt nur um 0,05 bis 0,15**, weil die Stoppel grün bleibt. Ein Hoch-Tief-Vergleich braucht für so kleine Abfälle zwei gut getroffene Aufnahmen (eine kurz vor, eine kurz nach dem Schnitt). Bei 13 bis 30 klaren Aufnahmen pro Saison (Niederham 2017–2026) ist das oft nicht gegeben.
2. **Das „Hoch“ ist eine einzelne Aufnahme.** Ist sie verrauscht (σ NDVI ≈ 0,035–0,038), verschiebt sich die Schwelle mit.
3. **Fester Mindestabstand von 25 Tagen und feste Monate (April–Oktober).** Ein früher Siloschnitt Ende April in einem warmen Jahr oder ein kurzer Abstand im Mai fällt heraus. Ein kalter April wird durchsucht, obwohl dort noch nicht gemäht wird.
4. **Sentinel-1 wird kaum genutzt.** Dabei gibt es 30 bis 65 Szenen (aufsteigend) pro Jahr, wolkenunabhängig.
5. **Folge für das Hybridmodell:** In den Zwillingsexperimenten waren übersehene oder falsch datierte Schnitte der Hauptfehler. Jeder verbesserte Schnitt verbessert also direkt die Assimilation in ModVege.

---

## 2. Die Methode von SatGrass (Dujakovic et al. 2025, Watzig et al. 2023)

### 2.1 Stufe 1: Regel auf Sentinel-2 (Watzig et al. 2023)

- Feld-Median-NDVI je Aufnahme, SCL-Wolkenmaske. Eine Aufnahme wird verworfen, wenn im 1,5-km-Umkreis mehr als 40 % oder auf dem Feld 10 % oder mehr bewölkt sind. Zusätzlich NDII und Helligkeitsindex (BI) gegen Wolkenreste.
- **Obere Hüllkurve:** Whittaker-Glättung, iterativ an die *oberen* Werte angepasst (Werte unter der Kurve bekommen in jeder Runde weniger Gewicht). Das Ergebnis ist die idealisierte Kurve „Wiese ungemäht“.
- **Residuum = Kurve − Messung.** Ein Residuum von **mindestens 0,061** ist ein Schnittkandidat. Der Wert stammt aus einer Parametersuche auf den österreichischen Referenzwiesen.
- Ein CatBoost-Klassifikator auf S2-Bändern, Indizes, AOT und Wasserdampf (WVP) entfernt Kandidaten, die in Wahrheit Wolken oder Dunst sind.
- Die genauen Werte für λ, die Zahl der Iterationen und die Gewichtung stehen im Fachartikel nicht. Er verweist auf Watzig et al. 2023 und Griffiths et al. 2020. Wir müssen sie also selbst bestimmen (siehe 5.2).

### 2.2 Stufe 2: Sentinel-1 und Wetter (Dujakovic et al. 2025)

- Merkmale: VH, VV und VH/VV, **nur aufsteigende Bahn** (absteigend brachte nichts). Dazu Globalstrahlung, Niederschlag, Wasserbilanz über 30 und 90 Tage, Lufttemperatur (INCA, 1 km).
- S1 wird mit Whittaker (λ = 1) geglättet und auf Tageswerte interpoliert. Jede Probe ist ein **15-Tage-Fenster** mit der Klasse „Schnitt“ oder „kein Schnitt“.
- Verwendung: (a) Ein S2-Kandidat wird verworfen, wenn die Wahrscheinlichkeit für „kein Schnitt“ über 0,98 liegt. (b) In S2-Lücken ab 10 Tagen wird ein Schnitt ergänzt, wenn die Schnittwahrscheinlichkeit über 0,99 liegt.

### 2.3 Gradtage statt Kalender

- GDD = max(0, (Tmax + Tmin)/2 − 2 °C), aufsummiert ab 1. Januar.
- Ein Schnitt wird erst ab **GDD 330** angenommen (Suchbereich 270–360).
- Nach jedem Schnitt beginnt die Summe am Folgetag neu. Die Schwelle sinkt je weiterem Aufwuchs um 10 (330, 320, 310 …).
- Das ersetzt den festen Mindestabstand von 27 Tagen aus der älteren Methode.

### 2.4 Güte

| | Trefferquote | Fehlalarme (FDR) | F-Score | Ø Datumsfehler |
|---|---|---|---|---|
| Nur Regel (S2) | – | 21 % | 0,77 | 4,3–4,6 Tage |
| Regel + CatBoost (S1, Wetter) | 0,79 | 16 % | 0,81 | 4,0 Tage |
| Österreich-Karte 2022 gegen Angaben der Landwirte | – | – | 0,67 | – |

Wichtig für den Vergleich: SatGrass zählt einen Treffer, wenn die Erkennung **3 Tage vor bis 20 Tage nach** dem wahren Schnitt liegt (asymmetrisch, weil der Satellit den Schnitt erst nach dem Überflug sieht). Wir zählen ±10 Tage. Ich werte künftig beides aus, damit wir vergleichbare Zahlen haben.

Datenbasis bei SatGrass: 184 Wiesen, 2020–2022, 619 Schnitte im Kern-Datensatz. **Die Daten und das CatBoost-Modell sind nicht veröffentlicht.** Stufe 1 und die Gradtag-Logik können wir nachbauen, Stufe 2 nur als einfache Regel, bis wir eigene Schnitttermine haben.

---

## 3. Was wir übernehmen und wie wir es anpassen

### 3.1 Übersicht

| Baustein | Übernahme | Anpassung an unsere App |
|---|---|---|
| Obere Hüllkurve (Whittaker, iterativ) | ja | auf NDVI **und** LAI, Tagesraster je Jahr |
| Residuum ≥ 0,061 | als Startwert | Schwelle zusätzlich relativ zum Rauschen des Feldes (k·σ), siehe 3.3 |
| GDD-Gate 330, −10 je Aufwuchs | ja | Tmax/Tmin aus unserem Wetter-Cache (DWD/Open-Meteo) |
| Wolken-Klassifikator (CatBoost auf S2) | nein (keine Labels) | Regeln: NDVI < 0,25, Rebound-Test (wie heute), optional AOT/Blau |
| S1-CatBoost | später | zunächst Regel auf geglätteten VH/VV/VH-VV-Fenstern, siehe 3.5 |
| LAI | bei SatGrass nicht in der Schnitterkennung | unser stärkstes Signal, bleibt als zweiter Kanal |

### 3.2 Hüllkurve

Neues Modul `heu/schnitt.py` (damit `satellite.py` nicht weiter wächst):

```text
whittaker(y_tag, w_tag, lam)        # Tagesraster 1.1.–31.12., w = 0 an Tagen ohne klare Aufnahme
                                     # Lösung (W + λ·DᵀD) z = W·y, D = 2. Differenzen, scipy.sparse
huellkurve(tage, werte, lam, n_iter, gewicht_unten)
    w = 1 für alle klaren Aufnahmen
    wiederhole n_iter-mal:
        z = whittaker(y, w, lam)
        r = z − y
        w = 1 wo r ≤ 0 (Messung über der Kurve)
        w = gewicht_unten · exp(−r / skala) wo r > 0   # tiefe Werte ziehen die Kurve kaum herunter
    return z, r
```

Startwerte für die Parametersuche: λ ∈ {10, 30, 100, 300}, n_iter ∈ {3, 5, 10}, gewicht_unten ∈ {0,05; 0,2}. SatGrass glättet die Wachstumsreihen im Ertragsmodell mit λ = 30. Das ist ein guter Anfang.

Wichtig bei dünnen Reihen: Zwischen zwei Aufnahmen, die 20 Tage auseinanderliegen, wird die Kurve linear überbrückt. Ein Schnitt in dieser Lücke ist im Residuum unsichtbar. Genau hier helfen S1 (3.5) und die Schnitthypothesen, die das EnKF schon hat (`schnitt_hypothesen`, `schnitt_nachtragen` in `heu/assimilation.py`).

### 3.3 Schwelle an unser Rauschen anpassen

Das NDVI-Rauschen auf Ost/West liegt bei σ ≈ 0,035–0,038 (406 klare Aufnahmen). 0,061 sind damit nur etwa **1,6–1,7 σ**. Weil die *obere* Hüllkurve zudem über der Mitte der Messungen liegt, haben auch ungemähte Aufnahmen ein positives Residuum. Unbehandelt erwarte ich deshalb etwa einen Fehlalarm je Saison und Feld.

Darum drei Absicherungen:

1. **Schwelle je Feld:** `schwelle = max(0,061; k · σ_robust)`, wobei σ_robust der MAD der Residuen in Phasen ohne Kandidat ist. k wird in der Parametersuche bestimmt (Startwert 2).
2. **Zweiter Kanal LAI:** relatives Residuum `(z_LAI − LAI) / z_LAI ≥ 0,30` (Startwert). Ein Schnitt gilt als erkannt, wenn
   - NDVI-Residuum ≥ Schwelle **und** LAI-Residuum > 0 (LAI fällt ebenfalls), oder
   - LAI-Residuum ≥ 0,30 **und** NDVI-Residuum ≥ 0,03 (das entspricht dem heutigen Kriterium „LAI“), oder
   - NDVI-Residuum ≥ 2 · Schwelle (starker Einbruch, auch ohne LAI).
3. **Dunstfilter wie heute:** Aufnahme mit NDVI < 0,25 verwerfen. Erreicht die nächste Aufnahme innerhalb von 12 Tagen wieder die Hüllkurve (Residuum < 0,5 · Schwelle) und 90 % des LAI, ist es Dunst und kein Schnitt. Nach einem Schnitt braucht der NDVI erfahrungsgemäß länger als 12 Tage, um wieder auf das alte Niveau zu kommen.

### 3.4 Vom Kandidaten zum Schnitt mit Zeitfenster

- Aufeinanderfolgende Kandidaten-Aufnahmen bilden **ein Ereignis** (Mähen, Heu liegt, Abfahren).
- `frueh` = letzte Aufnahme vor dem Ereignis ohne Kandidat, `spaet` = erste Kandidat-Aufnahme. Datum = Mitte, Unsicherheit = halber Abstand. Das ist dieselbe Schnittstelle wie heute, `assimilation.py` und `kalibrierung.py` müssen also nichts ändern.
- Liegt `frueh` mehr als 40 Tage vor `spaet`, bleibt der Schnitt erhalten, wird aber als `unsicher` markiert (heute wird er verworfen). Das EnKF verteilt die Mitglieder ohnehin über das Fenster.
- **GDD-Gate:** Ein Ereignis wird nur angenommen, wenn die Gradtagsumme seit Jahresbeginn bzw. seit dem letzten Schnitt die Schwelle erreicht hat (330, 320, 310 …). Liegen zwei Ereignisse darunter, gewinnt das stärkere. Damit fallen der feste Abstand von 25 Tagen und die Grenze „ab April“ weg. Die Grenze „bis Oktober“ bleibt als Sicherung.
- Optional (Startwert aus): ein Mindest-NDVI am Ereignis von 0,45, wie es `nutzung_je_jahr()` für gemähtes Grünland schon annimmt.

### 3.5 Sentinel-1 als Regel, ohne Training

Bis wir echte Schnitttermine haben, ersetzt eine nachvollziehbare Regel den CatBoost-Klassifikator:

- VV, VH (dB) und VH−VV (dB, entspricht dem Verhältnis) aus `sat_s1_*.csv`, nur aufsteigend (so lädt `fetch_cdse` schon heute), Whittaker λ = 1, Tagesraster.
- Für jeden Tag t: Differenz Mittel(t … t+7) − Mittel(t−7 … t−1) je Größe. Nach einem Schnitt fällt VH typischerweise, VH−VV ebenfalls, VV ist uneinheitlich (Feuchte).
- **Bestätigung:** ΔVH ≤ −1 dB und Δ(VH−VV) ≤ −0,5 dB im Schnittfenster. Das wird angezeigt und erhöht die Sicherheit, verwirft aber nichts.
- **Lücken-Ergänzung:** In einer S2-Lücke ab 10 Tagen, in der das GDD-Gate offen ist, wird ein Schnitt als **Hypothese** gemeldet (nicht als erkannter Schnitt), wenn ΔVH ≤ −1,5 dB und Δ(VH−VV) ≤ −0,8 dB. Die Hypothese geht in `schnitt_hypothesen` des EnKF. Die folgenden S2-Aufnahmen entscheiden dort über Resampling, ob sie stimmt.
- Regen am Aufnahmetag oder am Vortag (Wetter-Cache) stört VV/VH stark. Diese Szenen werden für die Regel ausgelassen.

Die Schwellen sind Startwerte aus der Literatur und unserem heutigen 1-dB-Kriterium. Sie werden nur synthetisch und an den Niederham-Ereignissen geprüft (siehe 5). **Ein trainierter Klassifikator** (CatBoost oder LightGBM, die Bibliothek für die geplante Fehlerkorrektur) kommt erst, wenn es ca. 100 bestätigte Schnitte gibt, etwa aus dem Erntetagebuch ab 2027.

### 3.6 Was am Code passiert

| Datei | Änderung |
|---|---|
| `heu/schnitt.py` (neu) | `whittaker`, `huellkurve`, `gdd`, `s1_signal`, `detect_cuts_huelle` |
| `heu/satellite.py` | `detect_cuts(..., methode="huelle" \| "hoch_tief", wetter=None)`. Der alte Algorithmus bleibt als `"hoch_tief"` erhalten. Ohne Wetter fällt das GDD-Gate auf den heutigen Kalender (April, 25 Tage) zurück. |
| `SCHNITT_SPALTEN` | zusätzlich `residuum_ndvi`, `residuum_lai`, `gdd`, `s1_delta_vh`, `art` (`erkannt` / `unsicher` / `hypothese`). Die bisherigen Spalten bleiben gleich. |
| `heu/config.py` | `SchnittKonfig` (λ, n_iter, Schwelle, k, GDD-Schwelle, GDD-Schritt, S1-Schwellen), Werte aus der Parametersuche |
| Aufrufer (`app_pages/0_Langt_mei_Hei.py`, `5_Wia_schaugts_aus.py`, `heu/relativ.py`, `heu/kalibrierung.py`) | Wetter übergeben. Hypothesen (`art == "hypothese"`) an das EnKF als `schnitt_hypothesen`, nicht als feste Schnitte |
| Grafik Satellit-Tab | Hüllkurve als Linie über den NDVI-Punkten, Kandidaten rot, S1-VH darunter, GDD-Gate als Schattierung. Damit siehst Du sofort, *warum* ein Schnitt erkannt wurde. |
| `tests/test_satellite.py`, neu `tests/test_schnitt.py` | Whittaker (Konstante bleibt konstant, Gewicht 0 wird interpoliert), Hüllkurve (einzelner Einbruch zieht die Kurve nicht herunter), GDD-Gate, die bisherigen Fälle sollen weiter bestehen |
| `scripts/schnitt_eval.py` | siehe 5.1 |

Optional (eigener Schritt, nur wenn die Auswertung Dunst als Hauptfehler zeigt): Das S2-Evalscript liefert zusätzlich B02 (Blau) und AOT. Dann lässt sich Dunst über „Blau hoch + NDVI tief“ erkennen. Dafür müsste der ganze S2-Cache ab 2017 einmal neu geladen werden (wie bei der LAI-Umstellung). Das kostet etwa eine halbe Stunde Laufzeit auf dem Mac und ist mit dem CDSE-Kontingent unproblematisch.

---

## 4. Ablauf der Umsetzung (Arbeitspakete)

**AP 0 – Ausgangsstand sichern (Du, 10 min).** Die heutigen Änderungen auf dem Mac committen und nach GitHub pushen, damit die Arbeit auf dem aktuellen Stand beginnt. GitHub hat derzeit einen älteren Stand.

**AP 1 – Auswertung erweitern, bevor der Algorithmus geändert wird (0,5 Tage).** Siehe 5.1. So messen wir alt und neu mit demselben Maßstab.

**AP 2 – Hüllkurve, Kandidaten, GDD-Gate (1 Tag).** `heu/schnitt.py`, Schalter in `detect_cuts`, Tests. Parametersuche auf den synthetischen Reihen.

**AP 3 – Sentinel-1-Regel und Hypothesen (0,5 Tage).** Inklusive Übergabe der Hypothesen an das EnKF.

**AP 4 – Echte Felder und Wirkung im Hybridmodell (0,5–1 Tag).** Siehe 5.2 und 5.3, kurzer Bericht mit Zahlen.

**AP 5 – Anzeige im Satellit-Tab, Umstellung des Standards (0,5 Tage).** Erst wenn AP 4 zeigt, dass die neue Methode mindestens gleich gut ist.

**Gesamt: 3 bis 3,5 Arbeitstage** für Claude, dazu Deine Läufe auf dem Mac (CDSE und Wetter sind aus der Cloud nicht erreichbar). Der Kern (AP 1 und 2) ist in 1,5 Tagen machbar. Die Schätzung von 1–2 Tagen aus dem Chat galt nur dafür.

---

## 5. Validierung

### 5.1 Synthetisch (Hauptmaßstab, weil echte Termine fehlen)

`scripts/schnitt_eval.py` wird erweitert:

1. **Zwei Zählweisen:** ±10 Tage (wie bisher) und −3/+20 Tage (wie SatGrass). Ausgabe: Treffer, Fehlalarme, verpasste Schnitte, Trefferquote, Präzision, **F-Score**, Ø und mittlere Datumsabweichung (Vorzeichen), Anteil Hypothesen, die stimmen.
2. **Realistischere Kunstreihen** in `heu/zwilling.py::synthetische_s2_reihe`:
   - Wolken **gehäuft** statt unabhängig (Markov-Kette: Schlechtwetterphasen von 1–3 Wochen). Heute sind 55 % der Überflüge zufällig bewölkt. Das ist zu günstig, weil echte Lücken länger sind.
   - Zahl der klaren Aufnahmen je Saison an Niederham angepasst (13–30).
   - Stoppel-NDVI: Prüfen, ob die Abfälle der Kunstreihe nach dem Schnitt der beobachteten Spanne von 0,05–0,15 entsprechen. Sonst ist der Test zu leicht.
   - Eine passende Kunst-S1-Reihe (VH-Abfall nach dem Schnitt mit Rauschen, Regeneffekt), damit AP 3 überhaupt getestet werden kann. Die Parameter dafür sind eine Annahme und werden im Bericht als solche benannt.
3. **Parametersuche** über λ, n_iter, k, Schwelle, GDD-Schwelle (270–360) und GDD-Schritt (0–30), getrennt nach Seeds: Die Hälfte der Seeds zum Suchen, die andere Hälfte zum Prüfen, damit wir nicht auf die Kunstdaten überanpassen.
4. **Vergleich:** `hoch_tief` (heute, 71 % / 74 %) gegen `huelle` ohne S1 gegen `huelle` mit S1. Ziel: F-Score auf der Prüfhälfte mindestens **+0,05** gegenüber heute, ohne dass die Präzision sinkt.

Grenze: Die synthetische Wahrheit ist ModVege mit unserer Schnittregel, das Rauschmodell ist an Ost/West angepasst. Gute Zahlen hier sind notwendig, aber nicht hinreichend.

### 5.2 Echte Felder (Plausibilität, da keine Schnitttermine vorliegen)

**Niederham (3,00 ha, Standardfeld, 2017–2026)**
- 2026 erkennt die App heute Schnitte in den Fenstern 02.–12.05. und 29.05.–26.06. Das zweite Fenster ist mit vier Wochen sehr breit. Ziel: kürzere Fenster oder ein zusätzlicher Schnitt in diesem Zeitraum, mit S1 begründet.
- Je Jahr: Zahl der Schnitte (für Bio-Dauergrünland im Alpenvorland plausibel 3 bis 5), Datum des 1. Schnitts gegen die Grünlandtemperatursumme (`heu/klima.py`), Abstände in Gradtagen.
- Alt gegen neu als Tabelle je Jahr: Wo unterscheiden sie sich, und wer hat nach Augenschein recht?

**Wiese Ost (3,67 ha) und Wiese West (3,21 ha)**
- Derselbe Betrieb mäht die beiden Wiesen meist am selben Tag oder kurz hintereinander. **Übereinstimmung Ost gegen West** ist deshalb ein guter Test ohne Wahrheit: Ein Schnitt, der nur auf einer Wiese erkannt wird, ist entweder ein Fehlalarm oder eine Lücke auf der anderen.
- Beide liegen nebeneinander und haben dieselben Wolken. Unterschiede kommen also aus der Erkennung, nicht aus dem Wetter.
- Wiese Reit und Aichlberg laufen mit, Reit wegen der Ackerjahre aber nur in den Grünlandjahren.

**Manuelle Stichprobe (empfohlen, ca. 1 Stunde für Dich).** Der Satellit-Tab zeigt schon das Sentinel-2-Bild zum Stichtag. Für 20 bis 30 strittige Ereignisse (alt und neu uneinig) schaust Du die Bilder vor und nach an: Schwaden, Mähstreifen oder Farbwechsel sind in Echtfarbe bei 3 ha oft gut zu sehen. Das Ergebnis kommt in `data/schnitte_manuell.csv` (Feld, Datum, sicher ja/nein/unklar). Das ist die erste echte Prüfgröße, die wir haben.

### 5.3 Wirkung im Hybridmodell

Das eigentliche Ziel ist nicht der F-Score, sondern die bessere Prognose. Darum laufen die Zwillingsexperimente (`scripts/qualitaet_zwilling.py`, `scripts/relativ_zwilling.py`) mit den neu erkannten Schnitten statt mit den alten. Kennzahlen: Mengenfehler in 14 Tagen (heute Juni 3,5 dt, August 3,1 dt mit Hybrid) und Fehler beim besten Schnitttag. Auf Niederham zusätzlich: verbessert sich der LAI-RMSE der Kalibrierung (heute 1,19)?

### 5.4 Extern (optional, später)

- **Offene Mähkarte Österreich 2023** (Miletich et al. 2025, Joanneum Research, Zenodo): Für Feldstücke im Innviertel, direkt gegenüber von Kirchweidach, könnten wir unsere Erkennung gegen deren Ergebnis laufen lassen. Achtung: Deren Termine stammen selbst aus Sentinel-2 (etwa 78 % Treffer), das ist also ein Vergleich und keine Wahrheit. Aufwand etwa 1 Tag, weil österreichische Feldgeometrien (INVEKOS, offen verfügbar) zu beschaffen sind.
- **Gumpenstein:** Bei einer Anfrage wegen Referenzdaten sollten wir ausdrücklich nach Schnittterminen grenznaher Wiesen fragen. Das wäre die beste Wahrheit, die realistisch zu bekommen ist.

---

## 6. Risiken

- **Dünne Reihen:** In Jahren mit 13 bis 16 klaren Aufnahmen bleibt jede Methode schwach. Die Hüllkurve verbessert vor allem die kleinen Abfälle, nicht die Lücken. Die Lücken muss S1 schließen, und dessen Regel ist ungeprüft.
- **Überanpassung an Kunstdaten:** deshalb Trennung von Such- und Prüf-Seeds und die echte Plausibilitätsprüfung.
- **Weide:** Wird eine Wiese beweidet, sinkt der NDVI langsam und nicht als Einbruch. Das wird nicht als Schnitt erkannt, was für Heu richtig ist. Für das Modell fehlt dann aber die Nutzung.
- **Mulchen, Nachsaat, Gülle:** können kurze Einbrüche erzeugen, die wie ein Schnitt aussehen. Gülle wirkt vor allem auf S1 (Feuchte).
- **Tagesgenauigkeit:** Auch SatGrass liegt im Mittel 4 Tage daneben. Für die Assimilation reicht das, weil das EnKF das Fenster als Unsicherheit trägt.

---

## 7. Offene Fragen an Dich

1. **Schnitttermine vom Betrieb:** Kann der Landwirt für Wiese Ost und West auch nur grob sagen, wann 2025 und 2026 gemäht wurde (z. B. aus Bio-Kontrolle, Schlagkartei, Lohnunternehmer-Rechnung, Fotos auf dem Handy)? Schon 10 bis 15 Termine würden die Validierung deutlich verbessern. Für Niederham weiß ich, dass es keine gibt.
2. **Mähen Ost und West in der Regel am selben Tag?** Davon hängt ab, wie streng ich die Übereinstimmung in 5.2 werte.
3. **Werden die Wiesen auch beweidet, gemulcht oder im Herbst nachgemäht?**
4. **Alten Algorithmus behalten?** Mein Vorschlag: als Schalter erhalten, bis eine Saison mit echten Terminen (2027) gezeigt hat, dass der neue besser ist.
5. **Manuelle Stichprobe (5.2):** Hast Du Lust und Zeit, 20 bis 30 Ereignisse im Satellit-Tab anzuschauen?
6. **Zusätzliche S2-Bänder (Blau, AOT) laden?** Nur wenn die Auswertung zeigt, dass Dunst die meisten Fehlalarme macht.
7. **Externer Vergleich mit der österreichischen Mähkarte (5.4):** jetzt, später oder gar nicht?

---

## 8. Quellen

- Dujakovic, A. et al. (2025): *Enhancing grassland cut detection using Sentinel-2 time series through integration of Sentinel-1 SAR and weather data.* Remote Sensing Applications: Society and Environment 37, 101453. https://www.sciencedirect.com/science/article/pii/S2352938525000060 (CC BY 4.0)
- Watzig, C. et al. (2023): Grünland-Schnitterkennung aus Sentinel-2 mit Whittaker-Hüllkurve (Grundlage von Stufe 1, im Fachartikel zitiert).
- Griffiths, P. et al. (2020): Towards national-scale characterization of grassland use intensity from integrated Sentinel-2 and Landsat time series. Remote Sensing of Environment 238.
- Miletich, P. et al. (2025): *Open and Free Sentinel-2 Mowing Event Data for Austria.* Remote Sensing 17(10), 1769. https://www.mdpi.com/2072-4292/17/10/1769
- Klingler, A. et al. (2025): European Journal of Agronomy 170, 127701 (SatGrass-Ertragsmodell, Whittaker λ = 30).
- Projektinterne Ergebnisse: `scripts/schnitt_eval.py`, Zwillingsexperimente vom 16.11.2026.

---

## 9. Ergebnis der Umsetzung (30.12.2026)

**Kurz:** Die Hüllkurven-Methode ist gebaut, getestet und als Schalter verfügbar (`detect_cuts(..., methode="huelle", wetter=...)`). Sie ist aber **nicht besser** als die bisherige Erkennung. Darum bleibt `hoch_tief` der Standard (`SCHNITT_METHODE` in `heu/satellite.py`). Sentinel-1 reagiert auf unseren Feldern nicht verlässlich auf Schnitte, deshalb bleiben die S1-Hypothesen aus.

### 9.1 Synthetisch (`python scripts/schnitt_eval.py`, 8 Seeds × 9 Jahre)

| Wolken | Methode | Trefferquote ±10 | Präzision ±10 | F ±10 | F −3/+20 |
|---|---|---|---|---|---|
| zufällig | hoch_tief | 70 % | 79 % | 0,74 | 0,55 |
| zufällig | Hülle + GDD | 69 % | 77 % | 0,73 | 0,51 |
| gehäuft | hoch_tief | 55 % | 72 % | 0,62 | 0,52 |
| gehäuft | Hülle + GDD | 56 % | 69 % | 0,62 | 0,48 |

- Ohne Gradtage ist die Hülle deutlich schlechter (Präzision 54–59 %). Die GDD-Regel ist also wichtig.
- Die Parametersuche (`--suche`, 120 Kombinationen, getrennte Such- und Prüf-Seeds) ergab λ = 1000, Schwelle 0,08 statt 0,061, LAI-Residuum 0,45. Mit den SatGrass-Startwerten (λ = 30, 0,061) lag der F-Score auf den Prüf-Seeds bei 0,59, mit den gefundenen Werten bei 0,67 (hoch_tief 0,68). `k·σ` brachte nichts.
- **Warum kein Gewinn:** Bei gehäuften Wolken hat nur bei 64 % der wahren Schnitte überhaupt eine klare Aufnahme in den 10 Tagen nach dem Schnitt (15 Tage: 73 %). Beide Methoden liegen schon nahe an dieser Grenze. Der Rest sind Lücken, die keine S2-Regel schließen kann.
- Unsere Datumsangabe (Mitte des Fensters) liegt im Mittel 1–2 Tage vor dem wahren Schnitt. Darum sind die Zahlen mit der SatGrass-Zählung (−3/+20) schlechter. Für das EnKF zählt das Fenster, nicht die Mitte.

### 9.2 Wirkung im Hybridmodell (`python scripts/qualitaet_zwilling.py --schnitt … --wolken … --nur-hybrid`)

Mittlerer Fehler Heu netto in 14 Tagen [dt], Hybrid:

| Wolken | Methode | 10. Mai | 25. Juni | 10. Aug. |
|---|---|---|---|---|
| zufällig | hoch_tief | 4,6 | 5,9 | 3,0 |
| zufällig | Hülle + GDD | 4,7 | 5,6 | 3,0 |
| gehäuft | hoch_tief | 5,4 | 4,7 | 2,5 |
| gehäuft | Hülle + GDD | 5,7 | 5,2 | 3,0 |

Bei gehäuften Wolken ist die Hülle etwas schlechter, bei zufälligen etwa gleich. Der beste Schnitttag ist mit der Hülle im Mittel 0,5–1,5 Tage ungenauer.

### 9.3 Echte Felder (Cache vom Mac, 2017–2026)

| Feld | hoch_tief | Hülle + GDD |
|---|---|---|
| Niederham | 32 Schnitte (2–4 je Jahr) | 37 (3–5 je Jahr) |
| Wiese Ost | 15 | 14 |
| Wiese West | 21 | 18 |
| Aichlberg | 22 | 24 |
| Ost und West am selben Termin (±7 Tage) | 5 | 9 |

- Die Hülle findet auf Niederham etwas mehr plausible Schnitte, und Ost/West passen besser zusammen. Ohne echte Termine ist das nur ein schwacher Hinweis.
- **Wiese Ost und West haben mit beiden Methoden nur 1–2 Schnitte je Jahr.** In der Reihe von Ost 2022 bleibt der LAI von Mai bis Juli bei etwa 3 ohne einen Einbruch. Das sieht eher nach Beweidung oder sehr spätem Schnitt aus als nach einem Fehler der Erkennung (siehe offene Frage 3).
- **Sentinel-1:** An den 37 Niederham-Schnitten fällt VH im Median nicht, sondern steigt (+0,5 dB). Nur 13 % erfüllen ΔVH ≤ −1 dB. Beim 1. Schnitt steigt VH sogar um 2–3 dB (Frühjahr, Bodenfeuchte). Eine S1-Regel ohne Training würde in Wolkenlücken vor allem Fehlalarme erzeugen. Deshalb ist `s1_hypothesen` aus. ΔVH steht als Spalte `s1_delta_vh` in der Tabelle.

### 9.4 Empfehlung

1. `hoch_tief` bleibt Standard. Die Hülle bleibt als Schalter für den Vergleich, sobald echte Termine da sind.
2. Den größten Hebel hat jetzt nicht die Erkennungsregel, sondern **echte Schnitttermine** (Erntetagebuch 2027, Angaben des Landwirts). Mit ihnen lassen sich beide Methoden prüfen und ein S1-Klassifikator trainieren.
3. Seit 2025 liefert Sentinel-2C eine dritte Aufnahme. Niederham hat jetzt 28–30 statt 13–21 klare Aufnahmen je Saison. Das verbessert beide Methoden von selbst.
4. AP 5 (Hüllkurve im Satellit-Tab) lohnt sich erst, wenn die Hülle Standard wird.

### 9.5 Geänderte Dateien

- neu: `heu/schnitt.py`, `tests/test_schnitt.py`, `docs/PLAN_schnitterkennung.md`
- `heu/satellite.py`: Schalter `methode`, Parameter `wetter`, neue Spalten `residuum_ndvi`, `residuum_lai`, `gdd`, `s1_delta_vh`, `art` (für `hoch_tief` leer bzw. „erkannt“). Die bisherige Funktion heißt jetzt `detect_cuts_hoch_tief`.
- `heu/zwilling.py`: `synthetische_s2_reihe(..., wolken_persistenz=0.0)`. Mit 0 ist das Verhalten wie vorher.
- `scripts/schnitt_eval.py`: F-Score, zwei Zählweisen, zwei Wolkenmodelle, Parametersuche.
- `scripts/qualitaet_zwilling.py`: Optionen `--schnitt`, `--wolken`, `--nur-hybrid`.
- Nicht geändert: alle App-Seiten und alle Dateien, die auf dem Mac am 30.12. lokal geändert waren.
