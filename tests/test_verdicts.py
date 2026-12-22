"""Verdikte an von Hand gesetzten Werten: jede Zahl im Text und jede Schwelle der Art steht hier."""

import qrm_constants as C
import qrm_evaluation as ev


def _k(**mehr):
    k = {"q": 100, "n": 200, "richtig": 0.78, "zeit": 35.8, "ohne": 0.0, "frist": 0.69, "abstand": 0.09, "se": 0.01, "frist_unten": 35, "frist_oben": 36}
    k.update(mehr)
    return k


def test_formatierung_mit_dezimalkomma():
    assert ev.komma(3.14159) == "3,14" and ev.komma(3.14159, 0) == "3" and ev.komma(0.5, 1) == "0,5"
    assert ev.prozent(0.783) == "78 %" and ev.prozent(0.7835, 1) == "78,3 %" and ev.prozent(1.0) == "100 %" and ev.prozent(0.0) == "0 %"
    assert ev.punkte(0.0912) == "+9,1 Punkte" and ev.punkte(-0.05) == "−5,0 Punkte" and ev.punkte(0.0) == "0,0 Punkte"


def test_verdikt_deutlich_besser_als_die_frist():
    art, text = ev.verdict_quorum(_k())
    assert art == "success"
    for teil in ("Quorum 100", "35,8 Schritten", "78 %", "69 %", "+9,0 Punkte", "Standardfehler 1,0"):
        assert teil in text, teil
    assert "Raten" not in text


def test_schwelle_zwei_standardfehler_ist_nicht_inklusive():
    assert ev.verdict_quorum(_k(abstand=0.02, se=0.01))[0] == "info"      # genau zwei Standardfehler: nicht erkennbar
    assert ev.verdict_quorum(_k(abstand=0.0201, se=0.01))[0] == "success"
    assert ev.verdict_quorum(_k(abstand=-0.02, se=0.01))[0] == "info"
    art, text = ev.verdict_quorum(_k(abstand=-0.0201, se=0.01))
    assert art == "warning" and "Hier ist die feste Frist besser." in text
    assert "nicht größer als der Zufall" in ev.verdict_quorum(_k(abstand=0.005, se=0.01))[1]


def test_verdikt_nahe_am_raten():
    assert "kaum besser als blindes Raten (20 %)" in ev.verdict_quorum(_k(richtig=0.29))[1]
    assert "Raten" not in ev.verdict_quorum(_k(richtig=0.30))[1]            # ab 30 % nicht mehr „kaum besser“ (Schwelle: Raten + 10 Punkte)


def test_verdikt_quorum_groesser_als_der_schwarm():
    art, text = ev.verdict_quorum(_k(q=201))
    assert art == "warning" and "Q = 201" in text and "200 Kundschafterinnen" in text and f"nach {C.HORIZONT - 1} Schritten" in text
    assert ev.verdict_quorum(_k(q=200))[0] != "warning" or "größer als der Schwarm" not in ev.verdict_quorum(_k(q=200))[1]


def test_verdikt_quorum_oft_nie_erreicht():
    """Ab 50 % ohne Quorum: nur bei einem Unterschied von höchstens zwei Standardfehlern „nicht erkennbar verschieden“, sonst wird der Unterschied genannt."""
    art, text = ev.verdict_quorum(_k(ohne=0.5, abstand=0.01, se=0.01, zeit=250.0))
    assert art == "info" and "50,0 %" in text and "nicht erkennbar verschieden" in text and "250,0 Schritte." in text
    art, text = ev.verdict_quorum(_k(ohne=0.62, abstand=0.104, se=0.023, zeit=200.0))
    assert art == "info" and "62,0 %" in text and "+10,4 Punkte" in text and "erkennbar besser" in text and "nicht erkennbar verschieden" not in text
    art, text = ev.verdict_quorum(_k(ohne=0.9, abstand=-0.1, se=0.02))
    assert art == "warning" and "Hier ist die feste Frist besser." in text
    assert ev.verdict_quorum(_k(ohne=0.49))[0] == "success"


def test_verdikt_ohne_quorum_rundet_nicht_auf_100():
    """99,8 % ohne Quorum stehen als 99,8 %, nicht als 100 % (Preset „Quorum zu hoch“)."""
    text = ev.verdict_quorum(_k(ohne=0.998, abstand=0.0, se=0.0, zeit=298.9))[1]
    assert "99,8 %" in text and "100 %" not in text and "Im Mittel dauert es 298,9 Schritte." in text


def test_verdikt_kurve_nennt_jede_zahl():
    text = ev.verdict_kurve([{"q": 70, "richtig": 0.5, "zeit": 12.34}, {"q": 100, "richtig": 0.78, "zeit": 35.8}])
    assert text == "Q = 70: 50 % richtig nach 12,3 Schritten; Q = 100: 78 % richtig nach 35,8 Schritten."


def test_zaehlung_der_vorteile_mit_von_hand_gesetzten_zeilen():
    t = {"faelle": {"a": [{"ohne": 0.0, "abstand": 0.1, "se": 0.01}, {"ohne": 0.0, "abstand": 0.01, "se": 0.01}, {"ohne": 0.0, "abstand": -0.1, "se": 0.01}],
                    "b": [{"ohne": 0.5, "abstand": 0.1, "se": 0.01}, {"ohne": 0.4999, "abstand": 0.0, "se": 0.0}]}}
    assert ev.qs_mit_vorteil(t) == {"besser": 1, "gleich": 2, "schlechter": 1}
