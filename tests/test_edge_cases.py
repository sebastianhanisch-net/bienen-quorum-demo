"""Randfälle: kleinster und größter Schwarm, Quorum über der Schwarmgröße, λ = 0 und λ = 1, σ = 0, ein Lauf, eine Kundschafterin."""

import numpy as np
import pytest

import qrm_algorithm as A
import qrm_constants as C
import qrm_evaluation as ev


def test_kleinster_und_groesster_schwarm_laufen_und_bleiben_im_schwarm():
    for n in (C.N_MIN, C.N_MAX):
        lauf = A.simuliere(C.LAM_MAX, C.SIGMA_MAX, C.GUETEN["schwer"], n, 3, 1)
        assert lauf.verlauf.shape == (C.HORIZONT, 3, 5)
        assert lauf.verlauf.sum(axis=2).max() <= n and lauf.verlauf.min() >= 0
        assert lauf.verlauf[0].sum() == 0                               # Schritt 0: niemand tanzt
        kv = A.kurven(lauf.verlauf)
        assert len(kv.richtig) == C.Q_MAX + 1


def test_quorum_ueber_der_schwarmgroesse_wird_nie_erreicht_und_ist_die_frist():
    n = C.N_MIN
    lauf = A.simuliere(0.8, 0.2, C.GUETEN["schwer"], n, 50, 4)
    kv = A.kurven(lauf.verlauf)
    assert kv.ohne[n + 1] == 1.0 and kv.zeit[n + 1] == C.HORIZONT - 1
    assert kv.richtig[n + 1] == kv.frist[C.HORIZONT - 1]
    f = A.frist_gleicher_dauer(kv, n + 1)
    assert f["abstand"] == 0.0 and f["abstand_se"] == 0.0
    assert kv.erste[n + 1].min() == C.HORIZONT


def test_quorum_gleich_schwarmgroesse_ist_erlaubt():
    """Q = n: alle müssen für denselben Ort tanzen; das gelingt kaum, aber ohne Fehler."""
    lauf = A.simuliere(0.9, 0.0, C.GUETEN["schwer"], C.N_MIN, 20, 4)
    kv = A.kurven(lauf.verlauf)
    assert 0.0 <= kv.ohne[C.N_MIN] <= 1.0 and kv.ohne[C.N_MIN] >= kv.ohne[C.N_MIN - 1]


def test_quorum_gleich_schwarmgroesse_kann_erreicht_werden():
    """Q = n heißt: alle tanzen zugleich für denselben Ort. Bei n = 50, λ 0,95, σ 1 geschieht das in rund der Hälfte der Läufe (2400 Läufe, Zufalls-Seed 7)."""
    lauf = A.simuliere(0.95, 1.0, C.GUETEN["schwer"], 50, 2400, 7)
    ohne = A.kurven(lauf.verlauf).ohne[50]
    assert 0.3 < ohne < 0.6 and round(1 - ohne, 2) == 0.54


def test_quorum_eins_entscheidet_beim_ersten_tanz():
    lauf = A.simuliere(0.5, 0.2, C.GUETEN["schwer"], 60, 30, 2)
    kv = A.kurven(lauf.verlauf, 3)
    erster = np.argmax(lauf.verlauf.sum(axis=2) > 0, axis=0)
    assert np.array_equal(kv.erste[1], erster)


def test_lambda_eins_findet_nie_einen_ort():
    """Wenn alle nur den Tänzen folgen und niemand tanzt, fängt nie jemand an (daher ist λ = 1 nicht wählbar)."""
    lauf = A.simuliere(1.0, 0.2, C.GUETEN["schwer"], 60, 5, 1)
    assert lauf.verlauf.max() == 0
    kv = A.kurven(lauf.verlauf, 5)
    assert kv.ohne[5] == 1.0 and kv.richtig[5] == 0.0                   # Gleichstand 0 gegen 0 zählt als falsch


def test_lambda_null_jede_sucht_allein_und_kein_hoher_stand():
    lauf = A.simuliere(0.0, 0.2, C.GUETEN["schwer"], 200, 20, 1)
    assert lauf.verlauf.max() < 100                                     # ohne Nachahmen bleibt jeder Ort klein: Erwartung am besten Ort 200·0,05·10/(1 + 1,7) ≈ 37
    assert A.kurven(lauf.verlauf, 100).ohne[100] == 1.0


def test_ein_lauf_und_eine_kundschafterin():
    lauf = A.simuliere(0.5, 0.5, C.GUETEN["schwer"], 1, 1, 1)
    assert lauf.verlauf.sum(axis=2).max() <= 1
    kv = A.kurven(lauf.verlauf, 3)
    f = A.frist_gleicher_dauer(kv, 1)
    assert f["abstand_se"] == 0.0 and 0.0 <= f["quorum"] <= 1.0


def test_ungerade_schwarmgroesse():
    lauf = A.simuliere(0.8, 0.2, C.GUETEN["klar"], 51, 4, 3)
    assert lauf.verlauf.sum(axis=2).max() <= 51


def test_sigma_null_gibt_genau_die_guete_als_dauer():
    """σ = 0, λ = 0, n = 1, ein Ort mit Güte 4: ein Tanz dauert genau vier Schritte (s … s + 3), danach folgt ein Schritt ohne Tanz."""
    lauf = A.simuliere(0.0, 0.0, (4.0,), 1, 200, 5)
    v = lauf.verlauf[:, :, 0]
    geprueft = 0
    for r in range(200):
        tanz = np.flatnonzero(v[:, r])
        if len(tanz) == 0 or tanz[0] + 4 >= C.HORIZONT:
            continue
        e = tanz[0]
        assert list(v[e:e + 4, r]) == [1, 1, 1, 1] and v[e + 4, r] == 0
        geprueft += 1
    assert geprueft > 100                                               # p = 0,05 je Schritt: fast jeder Lauf hat einen Tanz


def test_klarer_unterschied_der_orte_ist_der_letzte_ort_der_beste():
    for g in C.GUETEN.values():
        assert list(g) == sorted(g) and g[-1] > g[-2]
