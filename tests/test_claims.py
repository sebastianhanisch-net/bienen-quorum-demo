"""Jede Zahl der README-Befunde, geprüft gegen die festen Messreihen in `qrm_tables.json` (über dieselben Auswertungsfunktionen wie in der App)
und, wo billig, durch Neurechnen. Prozentzahlen stehen in der README auf ganze oder eine Nachkommastelle gerundet; hier gilt dieselbe Rundung."""

import json

import pytest

import qrm_algorithm as A
import qrm_constants as C
import qrm_evaluation as ev


@pytest.fixture(scope="module")
def t():
    return ev.tabellen()


def _z(t, lam, sigma, q, gueten="schwer", n=200):
    return ev.zeile_zu_q(ev.tabellen_zeilen(t, lam, sigma, gueten, n), q)


def _p(x, s=1):
    return round(100 * x, s)


def test_tabellen_haben_die_dokumentierten_einstellungen(t):
    e = t["einstellung"]
    assert (e["laeufe"], e["seed"], e["horizont"]) == (C.TABELLEN_LAEUFE, C.TABELLEN_SEED, C.HORIZONT) == (20000, 50000, 300)
    assert e["qs"] == list(C.TABELLEN_QS)
    assert set(t["faelle"]) == {ev.fall_schluessel(l, s, g, n) for g, n, l, s in C.TABELLEN_FAELLE}
    for schluessel, zeilen in t["faelle"].items():
        n = int(schluessel.split("/")[1])
        assert [z["q"] for z in zeilen] == [q for q in C.TABELLEN_QS if q <= n]


def test_voreinstellung_ueber_q(t):
    """README: Q = 20, 60, 100, 140 bei λ 0,8, σ 0,2: richtig 19,3 / 38,6 / 80,4 / 98,6 %, nach 3,7 / 8,6 / 35,7 / 111,2 Schritten."""
    erwartet = {20: (19.3, 3.7), 60: (38.6, 8.6), 100: (80.4, 35.7), 140: (98.6, 111.2)}
    for q, (richtig, zeit) in erwartet.items():
        z = _z(t, 0.8, 0.2, q)
        assert (_p(z["richtig"]), round(z["zeit"], 1)) == (richtig, zeit), q
    assert _p(_z(t, 0.8, 0.2, 100)["frist"]) == 71.0
    assert _p(_z(t, 0.8, 0.2, 100)["abstand"]) == 9.4 and _p(_z(t, 0.8, 0.2, 100)["se"], 2) == 0.24


def test_q_macht_den_schwarm_genauer_und_langsamer(t):
    """README: In der Voreinstellung wächst bei jedem Q der Reihe der Anteil richtig und die Dauer."""
    z = ev.tabellen_zeilen(t, 0.8, 0.2)
    for a, b in zip(z, z[1:]):
        assert b["richtig"] > a["richtig"] and b["zeit"] > a["zeit"], (a["q"], b["q"])


def test_kleines_q_ist_wertlos(t):
    """README: Q = 20 und 30 bei n = 200: in allen acht Fällen höchstens 27 % richtig (Raten: 20 %)."""
    werte = [_z(t, l, s, q, g)["richtig"] for g, n, l, s in C.TABELLEN_FAELLE if n == 200 for q in (20, 30)]
    assert len(werte) == 16 and max(werte) < 0.27 and _p(max(werte), 0) == 27


def test_quorum_gegen_frist_ueber_alle_faelle(t):
    """README: 105 Kombinationen aus Fall und Q; in 89 wird das Quorum in weniger als der Hälfte der Läufe verfehlt: 86 besser, 2 gleich, 1 schlechter; der größte Vorsprung 14,9 Punkte."""
    assert sum(len(v) for v in t["faelle"].values()) == 105
    assert ev.qs_mit_vorteil(t) == {"besser": 86, "gleich": 2, "schlechter": 1}
    assert _p(max(z["abstand"] for v in t["faelle"].values() for z in v)) == 14.9
    z = _z(t, 0.2, 0.2, 70)
    assert _p(z["abstand"]) == 14.9 and _p(z["ohne"]) == 21.6


def test_die_eine_ausnahme(t):
    """README: Die einzige erkennbar schlechtere Stelle ist λ 0,2, σ 0,2, Q = 50: −4,3 Punkte (Standardfehler 0,29)."""
    schlechter = [(k, z["q"]) for k, v in t["faelle"].items() for z in v if z["ohne"] < 0.5 and z["abstand"] < -2 * z["se"]]
    assert schlechter == [("schwer/200/0.2/0.2", 50)]
    z = _z(t, 0.2, 0.2, 50)
    assert _p(z["abstand"]) == -4.3 and _p(z["se"], 2) == 0.29 and _p(z["richtig"]) == 58.4 and _p(z["frist"]) == 62.7


def test_nachahmen(t):
    """README: Bei Q = 100, σ 0,2: λ 0,5 → 98,1 % nach 95,2 Schritten; 0,8 → 80,4 % nach 35,7; 0,9 → 66,4 % nach 27,0."""
    for lam, richtig, zeit in ((0.5, 98.1, 95.2), (0.8, 80.4, 35.7), (0.9, 66.4, 27.0)):
        z = _z(t, lam, 0.2, 100)
        assert (_p(z["richtig"]), round(z["zeit"], 1)) == (richtig, zeit), lam


def test_ungenauigkeit(t):
    """README: Bei λ 0,8, Q = 100: σ 1 → 75,1 % nach 68,5 Schritten (σ 0,2: 80,4 % nach 35,7)."""
    z = _z(t, 0.8, 1.0, 100)
    assert (_p(z["richtig"]), round(z["zeit"], 1)) == (75.1, 68.5)


def test_zu_hohes_q_faellt_auf_die_frist_zurueck(t):
    """README: λ 0,5, σ 0,2: Q = 140 wird in 98,7 % der Läufe nie erreicht (94,4 % richtig, die Frist gleicher Dauer ebenso), Q = 160 nie.
    λ 0,2: schon Q = 90 in 99,7 %, ab Q = 100 in über 99,99 %; dort 75,0 % richtig und kein Unterschied zur Frist."""
    z = _z(t, 0.5, 0.2, 140)
    assert _p(z["ohne"]) == 98.7 and _p(z["richtig"]) == 94.4 and _p(z["frist"]) == 94.4
    assert _z(t, 0.5, 0.2, 160)["ohne"] == 1.0
    assert _p(_z(t, 0.2, 0.2, 90)["ohne"]) == 99.7
    for q in (100, 120, 140, 160):
        z = _z(t, 0.2, 0.2, q)
        assert z["ohne"] > 0.9999 and _p(z["richtig"]) == 75.0 and abs(z["abstand"]) < 0.001


def test_klarer_unterschied(t):
    """README: klare Güten (10 gegen 6), λ 0,8: Q = 60 → 61,3 % (schwere Güten 38,6 %); Q = 100 → 99,0 % nach 18,7 Schritten (schwer: 80,4 % nach 35,7)."""
    assert _p(_z(t, 0.8, 0.2, 60, "klar")["richtig"]) == 61.3
    z = _z(t, 0.8, 0.2, 100, "klar")
    assert (_p(z["richtig"]), round(z["zeit"], 1)) == (99.0, 18.7)
    assert _p(_z(t, 0.8, 0.2, 60, "klar")["abstand"]) == 14.2          # der größte Vorsprung bei klaren Güten


def test_das_quorum_haengt_am_schwarm(t):
    """README: n = 100, λ 0,8, σ 0,2: Q = 60 → 77,3 % nach 49,5 Schritten (n = 200: 38,6 % nach 8,6); Q = 100 = n wird nie erreicht."""
    z = _z(t, 0.8, 0.2, 60, n=100)
    assert (_p(z["richtig"]), round(z["zeit"], 1)) == (77.3, 49.5)
    z = _z(t, 0.8, 0.2, 100, n=100)
    assert z["ohne"] == 1.0 and _p(z["richtig"]) == 97.5


def test_nachrechnung_der_tabelle_1_der_arbeit(t):
    """README: Nachrechnung der Tabelle 1 (4000 Läufe je Zelle): schwach höchstens 4,4 Punkte neben der Arbeit; streng: bei λ 0,5 rund 9 Punkte darüber (50,9 und 46,5 % gegen 41,6 und 37,6 %)."""
    assert t["einstellung"]["tabelle1_laeufe"] == C.TABELLE1_LAEUFE == 4000
    abstand_schwach, abstand_streng = {}, {}
    for (s, l), (streng, schwach) in C.TABELLE1_ARBEIT.items():
        k = t["tabelle1"][f"{s}/{l}"]
        abstand_schwach[(s, l)] = 100 * k["schwach"] - 100 * schwach / C.TABELLE1_ARBEIT_LAEUFE
        abstand_streng[(s, l)] = 100 * k["streng"] - 100 * streng / C.TABELLE1_ARBEIT_LAEUFE
    assert 4.3 < max(abs(v) for v in abstand_schwach.values()) <= 4.4
    assert [round(abstand_streng[(s, 0.5)], 1) for s in (0.2, 1.0)] == [9.3, 8.9]
    assert max(abs(abstand_streng[k]) for k in abstand_streng if k[1] != 0.5) < 6
    assert (_p(t["tabelle1"]["0.2/0.5"]["streng"]), _p(t["tabelle1"]["1.0/0.5"]["streng"])) == (50.9, 46.5)
    assert 41.6 == 100 * 104 / 250 and 37.6 == 100 * 94 / 250                  # die Werte der Arbeit: 104 und 94 von 250
    se_arbeit = 100 * (0.416 * 0.584 / 250) ** 0.5
    assert round(se_arbeit, 1) == 3.1                                          # der Abstand von 9 Punkten sind rund 3 Standardfehler der Arbeit


def test_tabelle_1_kriterien_an_von_hand_gesetzten_laeufen():
    """Schwach: bester Ort strikt vorn. Streng: zusätzlich mehr als das Doppelte des zweiten und mehr als 20 % tanzen (n = 10: mindestens 3 Tänzerinnen)."""
    import numpy as np
    v = np.zeros((C.HORIZONT, 5, 3), dtype=np.int16)
    v[-1] = [(1, 0, 5), (1, 0, 4), (2, 0, 4), (5, 0, 5), (0, 0, 0)]
    k = ev.kriterien(A.Lauf(v, 10, (1.0, 2.0, 3.0)))
    # Läufe: 5 gegen 1 (streng, 6 von 10 tanzen); 4 gegen 1 (streng); 4 gegen 2 (nicht mehr als das Doppelte: schwach); Gleichstand; keiner tanzt
    assert k["schwach"] == pytest.approx(3 / 5) and k["streng"] == pytest.approx(2 / 5)
    v[-1] = [(0, 0, 2), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)]
    assert ev.kriterien(A.Lauf(v, 10, (1.0, 2.0, 3.0)))["streng"] == 0.0        # 2 von 10 tanzen: genau 20 %, nicht mehr als 20 %


def test_ein_fall_der_tabelle_wird_neu_gerechnet():
    """Der kleinste Fall (n = 100, 20 000 Läufe) wird bit für bit neu gerechnet; `tools/qrm_make_tables.py --check` rechnet alle (rund 17 Minuten)."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("qrm_make_tables", Path(__file__).resolve().parent.parent / "tools" / "qrm_make_tables.py")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    neu = modul.rechne_fall("schwer", 100, 0.8, 0.2)
    alt = json.loads(json.dumps(ev.tabellen()["faelle"]["schwer/100/0.8/0.2"]))
    assert json.loads(json.dumps(neu)) == alt


def test_vorsprung_ist_oft_klein(t):
    """README: Von den 86 erkennbaren Vorsprüngen liegen 19 unter 1 Punkt und 47 unter 5 Punkten, der Median ist 4,7 Punkte; die größten Vorsprünge haben Standardfehler 0,36 (14,9) und 0,31 (14,2)."""
    v = ev.verteilung_vorteil(t)
    assert (v["anzahl"], v["unter1"], v["unter5"], round(v["median"], 1)) == (86, 19, 47, 4.7)
    assert _p(_z(t, 0.2, 0.2, 70)["se"], 2) == 0.36 and _p(_z(t, 0.8, 0.2, 60, "klar")["se"], 2) == 0.31


def test_zu_hohes_q_genauigkeit_faellt_wieder(t):
    """README: Die Genauigkeit steigt nicht immer mit Q: λ 0,5: Q = 100, 120, 140 geben 98,1, 96,2, 94,4 %; λ 0,2: Q = 70, 80, 90 geben 90,3, 77,4, 75,0 %. Q = 140 bei λ 0,5: Unterschied zur Frist −0,1 (±0,09)."""
    assert [_p(_z(t, 0.5, 0.2, q)["richtig"]) for q in (100, 120, 140)] == [98.1, 96.2, 94.4]
    assert [_p(_z(t, 0.2, 0.2, q)["richtig"]) for q in (70, 80, 90)] == [90.3, 77.4, 75.0]
    z = _z(t, 0.5, 0.2, 140)
    assert _p(z["abstand"]) == -0.1 and _p(z["se"], 2) == 0.09 and abs(z["abstand"]) <= 2 * z["se"]


def test_preset_hilfetexte_nennen_gemessene_zahlen(t):
    """Die Zahlen in `PRESET_HELP`: Q 40 → 22,8 %; Q 140 → 98,6 %; λ 0,5 Q 140 in 98,7 % ohne Quorum; λ 0,2 Q 60 → 80,8 %; klare Güten λ 0,5 Q 50 → 70,1 %."""
    h = C.PRESET_HELP
    assert "22,8 %" in h[C.PRESET_SCHNELL] and _p(_z(t, 0.8, 0.2, 40)["richtig"]) == 22.8
    assert "98,6 %" in h[C.PRESET_SORGFAELTIG] and _p(_z(t, 0.8, 0.2, 140)["richtig"]) == 98.6
    assert "98,7 %" in h[C.PRESET_ZU_HOCH] and _p(_z(t, 0.5, 0.2, 140)["ohne"]) == 98.7
    assert "80,8 %" in h[C.PRESET_ZERSTREUT] and _p(_z(t, 0.2, 0.2, 60)["richtig"]) == 80.8
    assert "70,1 %" in h[C.PRESET_KLAR] and _p(_z(t, 0.5, 0.2, 50, "klar")["richtig"]) == 70.1
    assert _p(_z(t, 0.5, 0.2, 70, "klar")["richtig"]) == 98.9                  # README: erst Q = 70 gibt 98,9 %
    assert C.PRESETS[C.PRESET_SCHNELL]["q"] == 40 and C.PRESETS[C.PRESET_ZERSTREUT]["q"] == 60 and C.PRESETS[C.PRESET_KLAR]["q"] == 50


def test_wenig_nachahmen_die_frist_ist_bei_manchen_q_deutlich_besser(t):
    """README, Gültigkeitsbereich: λ 0, σ 0,2: Frist erkennbar besser bei Q = 41 bis 43 (am meisten Q = 43: 57,2 gegen 69,3 %, −12,2 ±0,36); λ 0, σ 0: Q = 43 bis 45 (Q = 44: 48,4 gegen 82,3 %, −33,8 ±0,33);
    λ 0,1, σ 0,2: Q = 45 bis 48 (Q = 47: −8,1 ±0,32); λ 0, σ 0,2, Q = 50: +17,3 Punkte."""
    assert [z["q"] for z in ev.fein_zeilen(t, 0.0, 0.2)] == list(C.TABELLEN_FEIN_QS) == list(range(30, 66))
    z = ev.fein_zeilen(t, 0.0, 0.2)
    assert ev.erkennbar_schlechter(z) == [41, 42, 43]
    s = ev.schlechteste_stelle(z)
    assert (s["q"], _p(s["richtig"]), _p(s["frist"]), _p(s["abstand"]), _p(s["se"], 2)) == (43, 57.2, 69.3, -12.2, 0.36)
    assert _p(ev.zeile_zu_q(z, 50)["abstand"]) == 17.3
    z = ev.fein_zeilen(t, 0.0, 0.0)
    assert ev.erkennbar_schlechter(z) == [43, 44, 45]
    s = ev.schlechteste_stelle(z)
    assert (s["q"], _p(s["richtig"]), _p(s["frist"]), _p(s["abstand"]), _p(s["se"], 2)) == (44, 48.4, 82.3, -33.8, 0.33)
    z = ev.fein_zeilen(t, 0.1, 0.2)
    assert ev.erkennbar_schlechter(z) == [45, 46, 47, 48]
    s = ev.schlechteste_stelle(z)
    assert (s["q"], _p(s["abstand"]), _p(s["se"], 2)) == (47, -8.1, 0.32)


def test_fein_messreihe_wird_neu_gerechnet():
    """Der Fall λ 0,1 der feinen Messreihe wird bitgleich neu gerechnet (20 000 Läufe); `tools/qrm_make_tables.py --check` rechnet alles."""
    lauf = A.simuliere(0.1, 0.2, C.GUETEN["schwer"], 200, C.TABELLEN_LAEUFE, C.TABELLEN_SEED)
    kv = A.kurven(lauf.verlauf)
    zeilen = []
    for q in C.TABELLEN_FEIN_QS:
        k = ev.kennzahlen(kv, q, 200)
        zeilen.append({"q": q, "richtig": k["richtig"], "zeit": k["zeit"], "ohne": k["ohne"], "frist": k["frist"], "abstand": k["abstand"], "se": k["se"]})
    assert json.loads(json.dumps(zeilen)) == json.loads(json.dumps(ev.tabellen()["fein"]["schwer/200/0.1/0.2"]))
