"""Auswertung: Einstellungen, Kennzahlen zum gewählten Q, die Verdikte (reine Funktionen: Zahlen rein, (Art, Text) raus) und die festen Messreihen."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import qrm_algorithm as A
import qrm_constants as C

TABELLEN = Path(__file__).resolve().parent / "qrm_tables.json"
RATEN = 1.0 / 5.0            # ein Ort aus fünf, blind gewählt


def komma(x: float, stellen: int = 2) -> str:
    """Zahl mit Dezimalkomma."""
    return f"{x:.{stellen}f}".replace(".", ",")


def prozent(x: float, stellen: int = 0) -> str:
    """Anteil 0..1 als Prozentzahl mit Dezimalkomma."""
    return f"{komma(100 * x, stellen)} %"


def punkte(x: float, stellen: int = 1) -> str:
    """Differenz zweier Anteile (0..1) in Prozentpunkten, mit Vorzeichen."""
    wert = round(100 * x, stellen)
    return f"{'+' if wert > 0 else '−' if wert < 0 else ''}{komma(abs(wert), stellen)} Punkte"


@dataclass(frozen=True)
class Settings:
    n: int = C.DEFAULT_N
    q: int = C.DEFAULT_Q
    lam: float = C.DEFAULT_LAM
    sigma: float = C.DEFAULT_SIGMA
    gueten: str = C.DEFAULT_GUETEN
    laeufe: int = C.DEFAULT_LAEUFE
    seed: int = C.DEFAULT_SEED


def simulation_schluessel(s: Settings) -> tuple:
    """Alles, wovon die Läufe abhängen (ohne Q: Q ändert nur die Auswertung, nicht die Läufe)."""
    return (s.n, round(s.lam, 2), round(s.sigma, 2), s.gueten, s.laeufe, s.seed)


def simulation(n: int, lam: float, sigma: float, gueten: str, laeufe: int, seed: int):
    """Läufe rechnen und für alle Q auswerten: (Lauf, Kurven)."""
    lauf = A.simuliere(lam, sigma, C.GUETEN[gueten], n, laeufe, seed)
    return lauf, A.kurven(lauf.verlauf)


def kennzahlen(kv: A.Kurven, q: int, n: int) -> dict:
    """Alles zum gewählten Q: Quorum-Regel, Frist gleicher Dauer, Unterschied (gepaart), Anteil ohne Quorum."""
    f = A.frist_gleicher_dauer(kv, q)
    return {"q": q, "n": n, "richtig": f["quorum"], "zeit": float(kv.zeit[q]), "ohne": float(kv.ohne[q]), "frist": f["frist"],
            "abstand": f["abstand"], "se": f["abstand_se"], "frist_unten": f["unten"], "frist_oben": f["oben"]}


def tempo_genauigkeit(kv: A.Kurven, qs) -> dict:
    """Die beiden Kurven der Tempo-Genauigkeits-Abbildung: Quorum-Regel über Q und feste Frist über T (Schritte 1 … HORIZONT − 1)."""
    qs = list(qs)
    return {"q": qs, "q_zeit": [float(kv.zeit[q]) for q in qs], "q_richtig": [float(kv.richtig[q]) for q in qs],
            "t": list(range(1, len(kv.frist))), "t_richtig": [float(x) for x in kv.frist[1:]]}


def kriterien(lauf: A.Lauf) -> dict:
    """Die beiden Kriterien der Arbeit am letzten Zeitpunkt (Schritt 299): schwach = der beste Ort hat strikt die meisten Tänzerinnen;
    streng = außerdem mehr als doppelt so viele wie der zweitbeste Ort und weniger als 80 % der Kundschafterinnen tanzen nicht (mehr als 20 % tanzen)."""
    v = lauf.verlauf[-1].astype(np.int64)                          # (Läufe, k)
    beste = v[:, -1]
    andere = v[:, :-1].max(axis=1, initial=0)
    zweite = np.sort(v, axis=1)[:, -2] if v.shape[1] > 1 else np.zeros(len(v), dtype=np.int64)
    untaetig = lauf.n - v.sum(axis=1)
    schwach = beste > andere
    streng = schwach & (beste > 2 * zweite) & (untaetig < 0.8 * lauf.n)
    return {"schwach": float(schwach.mean()), "streng": float(streng.mean())}


# ---------------------------------------------------------------- Verdikte

def verdict_quorum(k: dict) -> tuple[str, str]:
    """Verdikt zum gewählten Q. `k` wie von `kennzahlen`; ein Unterschied gilt als erkennbar, wenn er mehr als zwei Standardfehler beträgt."""
    q, n = k["q"], k["n"]
    if q > n:
        return "warning", (f"Das Quorum Q = {q} ist größer als der Schwarm ({n} Kundschafterinnen) und wird nie erreicht. "
                           f"Entschieden wird immer erst nach {C.HORIZONT - 1} Schritten, nach dem Ort mit den meisten Tänzerinnen.")
    zeit = f"{komma(k['zeit'], 1)} Schritten"
    vergleich = (f"eine feste Frist mit derselben mittleren Dauer in {prozent(k['frist'])} ({punkte(k['abstand'])}, Standardfehler {komma(100 * k['se'], 1)})")
    if k["ohne"] >= 0.5:
        kopf = (f"In {prozent(k['ohne'], 1)} der Läufe wird das Quorum nie erreicht; dann entscheidet nach {C.HORIZONT - 1} Schritten der Ort mit den meisten Tänzerinnen. "
                f"Im Mittel dauert es {komma(k['zeit'], 1)} Schritte. ")
        if abs(k["abstand"]) <= 2 * k["se"]:
            return "info", kopf + f"Der Schwarm trifft den besten Ort in {prozent(k['richtig'])} der Läufe, {vergleich}: nicht erkennbar verschieden."
        art = "warning" if k["abstand"] < 0 else "info"
        zusatz = " Hier ist die feste Frist besser." if k["abstand"] < 0 else " Hier ist das Quorum erkennbar besser."
        return art, kopf + f"Der Schwarm trifft den besten Ort in {prozent(k['richtig'])} der Läufe, {vergleich}." + zusatz
    satz = f"Mit Quorum {q} entscheidet der Schwarm im Mittel nach {zeit} und trifft den besten Ort in {prozent(k['richtig'])} der Läufe; {vergleich}."
    schwach = "" if round(k["richtig"] - RATEN, 9) >= 0.1 else f" Das ist kaum besser als blindes Raten ({prozent(RATEN)})."
    if k["abstand"] > 2 * k["se"]:
        return "success", satz + schwach
    if k["abstand"] < -2 * k["se"]:
        return "warning", satz + " Hier ist die feste Frist besser." + schwach
    return "info", satz + " Der Unterschied ist nicht größer als der Zufall der Läufe." + schwach


def verdict_kurve(zeilen: list[dict]) -> str:
    """Satz unter der Q-Kurve aus drei Punkten (kleineres, gewähltes, größeres Q): richtiger und langsamer."""
    teile = [f"Q = {z['q']}: {prozent(z['richtig'])} richtig nach {komma(z['zeit'], 1)} Schritten" for z in zeilen]
    return "; ".join(teile) + "."


# ---------------------------------------------------------------- Messreihen

@lru_cache(maxsize=1)
def tabellen() -> dict:
    return json.loads(TABELLEN.read_text(encoding="utf-8"))


def fall_schluessel(lam: float, sigma: float, gueten: str = "schwer", n: int = 200) -> str:
    return f"{gueten}/{n}/{lam}/{sigma}"


def fein_zeilen(t: dict, lam: float, sigma: float, gueten: str = "schwer", n: int = 200) -> list[dict]:
    """Zeilen der feinen Messreihe (wenig oder kein Nachahmen, Q = 30 … 65 in Einerschritten)."""
    return t["fein"][fall_schluessel(lam, sigma, gueten, n)]


def tabellen_zeilen(t: dict, lam: float, sigma: float, gueten: str = "schwer", n: int = 200) -> list[dict]:
    """Zeilen einer Messreihe (je Q): richtig, zeit, ohne, frist, abstand, se."""
    return t["faelle"][fall_schluessel(lam, sigma, gueten, n)]


def zeile_zu_q(zeilen: list[dict], q: int) -> dict:
    return next(z for z in zeilen if z["q"] == q)


def verteilung_vorteil(t: dict) -> dict:
    """Wie groß sind die erkennbaren Vorsprünge (Unterschied über zwei Standardfehler, Quorum in weniger als der Hälfte der Läufe verfehlt)? Anzahl unter 1 Punkt, unter 5 Punkten, Median in Punkten, Anzahl."""
    werte = sorted(100 * z["abstand"] for v in t["faelle"].values() for z in v if z["ohne"] < 0.5 and z["abstand"] > 2 * z["se"])
    mitte = werte[len(werte) // 2] if len(werte) % 2 else (werte[len(werte) // 2 - 1] + werte[len(werte) // 2]) / 2
    return {"anzahl": len(werte), "unter1": sum(w < 1 for w in werte), "unter5": sum(w < 5 for w in werte), "median": mitte}


def schlechteste_stelle(zeilen: list[dict]) -> dict:
    """Die Zeile mit dem kleinsten Unterschied Quorum minus Frist (das Quorum wird dort in weniger als der Hälfte der Läufe verfehlt)."""
    return min((z for z in zeilen if z["ohne"] < 0.5), key=lambda z: z["abstand"])


def erkennbar_schlechter(zeilen: list[dict]) -> list[int]:
    """Alle Q, bei denen die Frist erkennbar besser ist (Unterschied unter minus zwei Standardfehlern, Quorum in weniger als der Hälfte der Läufe verfehlt)."""
    return [z["q"] for z in zeilen if z["ohne"] < 0.5 and z["abstand"] < -2 * z["se"]]


def qs_mit_vorteil(t: dict) -> dict:
    """Zählung über alle gemessenen Fälle und Q: Quorum erkennbar besser, nicht erkennbar verschieden, erkennbar schlechter als die Frist gleicher Dauer.
    Ein Fall ohne Quorum in mehr als der Hälfte der Läufe zählt nicht mit (dort ist die Regel die Frist)."""
    besser = gleich = schlechter = 0
    for zeilen in t["faelle"].values():
        for z in zeilen:
            if z["ohne"] >= 0.5:
                continue
            if z["abstand"] > 2 * z["se"]:
                besser += 1
            elif z["abstand"] < -2 * z["se"]:
                schlechter += 1
            else:
                gleich += 1
    return {"besser": besser, "gleich": gleich, "schlechter": schlechter}
