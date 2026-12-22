"""Bausteine des Kerns an Handwerten: Zufallsstrom, Quantiltabelle, Dauer, Schwellen, Auswertung für alle Q, Frist gleicher Dauer."""

import math

import numpy as np
import pytest

import qrm_algorithm as A
import qrm_constants as C
import qrm_quantile as QT
import qrm_rng as R

MASK = (1 << 64) - 1


def _skalar(schluessel: int, zaehler: int) -> int:
    g = R.SplitMix64(schluessel)
    for _ in range(zaehler + 1):
        z = g.next_u64()
    return z


def test_zufallszahl_ist_die_zaehler_te_zahl_von_splitmix64():
    for schluessel in (0, 1, 0xDEADBEEFCAFEBABE, MASK):
        for zaehler in (0, 1, 2, 17):
            erwartet = _skalar(schluessel, zaehler)
            assert int(A.zufallszahl(np.uint64(schluessel), np.uint64(zaehler))) == erwartet


def test_laufschluessel_ist_der_ausgang_zum_zustand_seed_mal_2_hoch_32_plus_r():
    schluessel = A.laufschluessel(7, 4)
    for r in range(4):
        zustand = (7 * (1 << 32) + r - 0x9E3779B97F4A7C15) & MASK          # next_u64 addiert GAMMA zuerst
        assert int(schluessel[r]) == R.SplitMix64(zustand).next_u64()
    assert len(set(schluessel.tolist())) == 4
    assert not np.array_equal(schluessel, A.laufschluessel(8, 4))


def test_quantiltabelle_hat_die_form_und_die_werte_der_normalverteilung():
    z = A.normalquantile()
    assert len(z) == QT.GROESSE == 1 << C.INDEX_BITS
    assert np.all(np.diff(z) > 0)
    assert np.array_equal(z, -z[::-1])                              # symmetrisch
    for i in (0, 1, 100, 1000, 2047):
        p = 0.5 * (1.0 + math.erf(z[i] / math.sqrt(2.0)))
        assert p == pytest.approx((i + 0.5) / QT.GROESSE, abs=1e-13)
    assert z[0] == pytest.approx(-3.668329285121323)                # Φ⁻¹(0,5/4096), Handwert aus der Tabelle der Normalverteilung (3,668 ± 0,0001)


def test_quantiltabelle_stimmt_mit_der_erzeugung_ueberein():
    """tools/qrm_make_quantiles.py --check rechnet die Tabelle mit 60 Dezimalstellen neu und vergleicht."""
    import subprocess
    import sys
    from pathlib import Path
    wurzel = Path(__file__).resolve().parent.parent
    ergebnis = subprocess.run([sys.executable, str(wurzel / "tools" / "qrm_make_quantiles.py"), "--check"], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=300)
    assert "GESAMT: 0 Abweichungen" in ergebnis.stdout, ergebnis.stdout + ergebnis.stderr


def test_dauer_ist_aufgerundet_mindestens_1_und_hoechstens_horizont():
    d = A.dauer_tabelle(C.GUETEN["schwer"], 0.0)
    assert np.array_equal(d[1:, 0], [3, 5, 7, 9, 10]) and np.array_equal(d[1:, -1], [3, 5, 7, 9, 10])   # σ = 0: genau die Güte
    assert np.all(d[0] == 0)
    d = A.dauer_tabelle((3.0, 10.0), 1.0)
    assert d.min() == 0 and d[1:].min() == 1 and d.max() == C.HORIZONT
    z = A.normalquantile()
    assert d[2, 2048] == min(C.HORIZONT, max(1, math.ceil(10.0 * math.exp(z[2048]))))   # z[2048] > 0, Handrechnung in Python
    assert d[2, 4095] == C.HORIZONT                                                  # 10·e^3,67 ≈ 394 → begrenzt


@pytest.mark.parametrize("gueten", sorted(C.GUETEN))
def test_aufrunden_ist_auf_jeder_plattform_gleich(gueten):
    """Die Dauer nutzt exp aus der Bibliothek; eine Abweichung in der letzten Stelle ändert die Aufrundung nur, wenn q·exp(σz) fast genau eine ganze Zahl ist.
    Für alle σ der Regler (Schritt 0,1) und alle Güten liegt keiner der 4096 Werte näher als 1e-9 (relativ) an einer ganzen Zahl."""
    z = A.normalquantile()
    for sigma in [round(0.1 * i, 1) for i in range(1, 11)]:
        for q in C.GUETEN[gueten]:
            x = q * np.exp(sigma * z)
            rest = np.abs(x - np.round(x)) / x
            mask = np.round(x) >= 1
            assert rest[mask].min() > 1e-9, (sigma, q)


def test_schwellen_von_hand():
    """k = 2, n = 10, λ = 0,5, vier nicht tanzende und je drei tanzende: p = (0,65; 0,175; 0,175), Grenzen bei 0,65 und 0,825 mal 2³²."""
    zahl = np.array([[4, 3, 3]])
    s = A.wahl_schwellen(zahl, 10, 0.5, 2)
    assert s.shape == (1, 2)
    assert s[0, 0] == 2791728742 and s[0, 1] == 3543348019
    # λ = 0: die Tänze der anderen zählen nicht, Wahrscheinlichkeiten 0,9 / 0,05 / 0,05
    s0 = A.wahl_schwellen(zahl, 10, 0.0, 2)
    assert s0[0, 0] == int(0.9 * 2**32) and s0[0, 1] == int(0.95 * 2**32)


def _kurven_langsam(verlauf):
    schritte, laeufe, k = verlauf.shape
    ergebnis = {}
    for q in (1, 3, 10, 25, 40):
        richtig = zeit = ohne = 0
        for r in range(laeufe):
            erste = next((s for s in range(schritte) if verlauf[s, r].max() >= q), schritte)
            ohne += erste == schritte
            s = min(erste, schritte - 1)
            zeit += s
            richtig += verlauf[s, r, -1] > verlauf[s, r, :-1].max()
        ergebnis[q] = (richtig / laeufe, zeit / laeufe, ohne / laeufe)
    return ergebnis


def test_kurven_stimmen_mit_der_einfachen_schleife_ueberein(lauf_klein):
    kv = A.kurven(lauf_klein.verlauf, 40)
    for q, (richtig, zeit, ohne) in _kurven_langsam(lauf_klein.verlauf).items():
        assert kv.richtig[q] == pytest.approx(richtig, abs=1e-12)
        assert kv.zeit[q] == pytest.approx(zeit, abs=1e-12)
        assert kv.ohne[q] == pytest.approx(ohne, abs=1e-12)
    # feste Frist: Anteil der Läufe, in denen der beste Ort zum Zeitpunkt s vorn liegt
    v = lauf_klein.verlauf
    for s in (0, 5, 100, 299):
        assert kv.frist[s] == pytest.approx(np.mean([v[s, r, -1] > v[s, r, :-1].max() for r in range(v.shape[1])]))


def test_kurven_handbeispiel():
    """Zwei Läufe, drei Orte, 300 Schritte, von Hand: Lauf 0 erreicht 5 Tänzerinnen im Schritt 2 (Ort 3 vorn), Lauf 1 nie 5 (Ort 1 hat 4, Ort 3 hat 3)."""
    v = np.zeros((C.HORIZONT, 2, 3), dtype=np.int16)
    v[2:, 0, :] = (1, 2, 5)
    v[1:, 1, :] = (4, 0, 3)
    kv = A.kurven(v, 6)
    assert list(kv.erste[5]) == [2, C.HORIZONT] and list(kv.erste[4]) == [2, 1] and list(kv.erste[1]) == [2, 1]
    assert kv.richtig[5] == 0.5 and kv.richtig[4] == 0.5       # Lauf 0 richtig; Lauf 1 am Ende Ort 1 (4 gegen 3) falsch
    assert kv.zeit[5] == (2 + 299) / 2 and kv.zeit[4] == (2 + 1) / 2
    assert kv.ohne[5] == 0.5 and kv.ohne[4] == 0.0 and kv.ohne[6] == 1.0
    v[1:, 1, :] = (3, 0, 3)                                    # Gleichstand im besten Ort: zählt nicht als richtig
    assert A.kurven(v, 6).richtig[5] == 0.5
    assert bool(A.bester_vorn(v)[10, 1]) is False


def test_frist_gleicher_dauer_hat_genau_die_mittlere_dauer_des_quorums(lauf_klein):
    kv = A.kurven(lauf_klein.verlauf, 40)
    for q in (3, 10, 25):
        f = A.frist_gleicher_dauer(kv, q)
        mittel = (1 - f["gewicht_oben"]) * f["unten"] + f["gewicht_oben"] * f["oben"]
        assert mittel == pytest.approx(kv.zeit[q], abs=1e-12)
        erwartet = (1 - f["gewicht_oben"]) * kv.frist[f["unten"]] + f["gewicht_oben"] * kv.frist[f["oben"]]
        assert f["frist"] == pytest.approx(erwartet, abs=1e-12)
        assert f["quorum"] == pytest.approx(kv.richtig[q], abs=1e-12)
        assert f["abstand"] == pytest.approx(f["quorum"] - f["frist"], abs=1e-12)
        assert f["abstand_se"] >= 0


def test_frist_bei_nie_erreichtem_quorum_ist_dasselbe_wie_das_quorum():
    """Wird das Quorum nie erreicht, entscheidet das Quorum nach 299 Schritten, die Frist ebenfalls: kein Unterschied, kein Streuen."""
    v = np.zeros((C.HORIZONT, 4, 3), dtype=np.int16)
    v[1:, :, 2] = (3, 1, 4, 3)
    v[1:, :, 0] = 2
    kv = A.kurven(v, 10)
    f = A.frist_gleicher_dauer(kv, 10)
    assert f["abstand"] == 0.0 and f["abstand_se"] == 0.0 and f["quorum"] == f["frist"]
    assert f["unten"] == C.HORIZONT - 1 and f["gewicht_oben"] == 0.0
