"""Orakel-Tests bienen-quorum-demo / bienen_quorum: andere Rechenwege für dasselbe Modell.

1. Schleife über jede einzelne Kundschafterin mit dem skalaren SplitMix64 (`qrm_rng.SplitMix64`) gegen die gemeinsame Rechnung über alle Läufe und alle freien Kundschafterinnen
   auf einmal. Beide sind Bit für Bit gleich, weil dieselben Zufallszahlen verwendet werden: Zähler (s − 1)·⌈n/2⌉ + j für die Ortswahl der Nummern 2j und 2j + 1 (obere und untere
   32 Bit), DAUER_ZAEHLER + (s − 1)·n + i für die Dauer der Nummer i.
2. Geschlossene Formel: λ = 0, σ = 0: im stationären Zustand tanzt der Anteil π_j·q_j / (1 + Σ π_i·q_i) am Ort j (Erneuerungstheorem).
3. Geschlossene Formel: eine einzige Kundschafterin und ein Ort, λ beliebig: der erste Tanz folgt einer geometrischen Verteilung.
4. Unabhängigkeit der Läufe: das Ergebnis eines Laufs hängt nicht von der Zahl der anderen Läufe ab."""

import numpy as np
import pytest

import qrm_algorithm as A
import qrm_constants as C
import qrm_rng as R

MASK = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15


def _strom(schluessel: int, zaehler: int) -> int:
    """Die `zaehler`-te Zahl (ab 0) des Stroms: der Zustand nach `zaehler` Schritten ist schluessel + zaehler·GAMMA, `next_u64` macht den letzten Schritt."""
    return R.SplitMix64((schluessel + zaehler * GAMMA) & MASK).next_u64()


def _orakel(lam, sigma, gueten, n, seed, lauf_nr, tabelle):
    """Ein Lauf, Kundschafterin für Kundschafterin. Gibt (Schritte, k) Tänzerinnen je Ort zurück."""
    k = len(gueten)
    schluessel = R.SplitMix64(((seed << 32) + lauf_nr - GAMMA) & MASK).next_u64()
    pi = [1 - k * C.PI_ORT] + [C.PI_ORT] * k
    ende = [0] * n               # Ort 0 = tanzt nicht; sonst (Ort, letzter Schritt + 1)
    ort = [0] * n
    verlauf = [[0] * k for _ in range(C.HORIZONT)]
    cache = {}

    def strom(z):
        if z not in cache:
            cache[z] = _strom(schluessel, z)
        return cache[z]
    for s in range(1, C.HORIZONT):
        zaehlt_vor = [sum(1 for b in range(n) if ort[b] == j and ende[b] > s - 1) for j in range(1, k + 1)]    # tanzen im Schritt s − 1
        tanzt_vor = [b for b in range(n) if ort[b] and ende[b] > s - 1]
        frei = [b for b in range(n) if b not in tanzt_vor]
        f = [(n - sum(zaehlt_vor)) / n] + [c / n for c in zaehlt_vor]
        p = [(1 - lam) * pi[j] + lam * f[j] for j in range(k + 1)]
        kum, a = [], 0.0
        for j in range(k):
            a += p[j]
            kum.append(a)
        grenzen = [min(int(np.floor(c * 2.0**32)), 2**32) for c in kum]
        for i, b in enumerate(frei):
            roh = strom((s - 1) * ((n + 1) // 2) + i // 2)
            u = (roh >> 32) if i % 2 == 0 else (roh & 0xFFFFFFFF)
            gewaehlt = sum(1 for g in grenzen if u >= g)
            if gewaehlt == 0:
                ort[b], ende[b] = 0, 0
                continue
            w = strom(A.DAUER_ZAEHLER + (s - 1) * n + i)
            d = int(tabelle[gewaehlt][w & ((1 << C.INDEX_BITS) - 1)])
            ort[b], ende[b] = gewaehlt, min(s + d, C.HORIZONT)
        for j in range(1, k + 1):
            verlauf[s][j - 1] = sum(1 for b in range(n) if ort[b] == j and ende[b] > s)
    return np.array(verlauf)


@pytest.mark.parametrize("lam,sigma,n", [(0.6, 0.5, 12), (0.9, 1.0, 7), (0.0, 0.2, 9), (0.8, 0.0, 15)])
def test_schleife_ueber_jede_kundschafterin_ist_bitgleich(lam, sigma, n):
    gueten = C.GUETEN["schwer"]
    lauf = A.simuliere(lam, sigma, gueten, n, 3, 11)
    tabelle = A.dauer_tabelle(gueten, sigma)
    for r in range(3):
        assert np.array_equal(lauf.verlauf[:, r, :], _orakel(lam, sigma, gueten, n, 11, r, tabelle)), (lam, sigma, n, r)


def test_stationaerer_anteil_ohne_nachahmen_und_ohne_streuung():
    """λ = 0, σ = 0, n = 300: Anteil am Ort j = π_j·q_j / (1 + Σ π_i·q_i). Mittel über 100 Läufe und die Schritte 150 … 299."""
    gueten = C.GUETEN["schwer"]
    lauf = A.simuliere(0.0, 0.0, gueten, 300, 100, 5)
    messung = lauf.verlauf[150:].mean(axis=(0, 1)) / 300
    nenner = 1 + sum(C.PI_ORT * q for q in gueten)
    for j, q in enumerate(gueten):
        assert messung[j] == pytest.approx(C.PI_ORT * q / nenner, rel=0.02), j


def test_eine_kundschafterin_der_erste_tanz_ist_geometrisch():
    """n = 1, ein Ort, λ = 0,4: ohne Tänze anderer wählt sie den Ort mit p = 0,6·0,05 je Schritt; E[erster Schritt mit Tanz] (300, wenn nie) in geschlossener Form."""
    lam = 0.4
    p = (1 - lam) * C.PI_ORT
    erwartet = sum(s * (1 - p) ** (s - 1) * p for s in range(1, C.HORIZONT)) + C.HORIZONT * (1 - p) ** (C.HORIZONT - 1)
    laeufe = 20000
    lauf = A.simuliere(lam, 0.0, (4.0,), 1, laeufe, 1)
    erste = A.kurven(lauf.verlauf, 3).erste[1]
    se = erste.std(ddof=1) / np.sqrt(laeufe)
    assert abs(erste.mean() - erwartet) < 4 * se


def test_ein_lauf_haengt_nicht_von_den_anderen_laeufen_ab():
    gueten = C.GUETEN["schwer"]
    klein = A.simuliere(0.8, 0.2, gueten, 40, 4, 9)
    gross = A.simuliere(0.8, 0.2, gueten, 40, 25, 9)
    assert np.array_equal(klein.verlauf, gross.verlauf[:, :4, :])


def test_verschiedene_zufalls_seeds_geben_verschiedene_laeufe_und_gleiche_seeds_gleiche():
    gueten = C.GUETEN["schwer"]
    a = A.simuliere(0.8, 0.2, gueten, 40, 5, 1).verlauf
    assert np.array_equal(a, A.simuliere(0.8, 0.2, gueten, 40, 5, 1).verlauf)
    assert not np.array_equal(a, A.simuliere(0.8, 0.2, gueten, 40, 5, 2).verlauf)
