"""Fest gerechnete Messreihen nach qrm_tables.json; `--check` rechnet nach und meldet jede Abweichung.

Aufruf (aus dem Demo-Ordner):  <python> tools/qrm_make_tables.py [--check] [--teil faelle|tabelle1] [--fall <Schlüssel>]
Teile: `faelle` (20 000 Läufe je Fall und Q), `fein` (wenig Nachahmen, Q in Einerschritten, 20 000 Läufe) und `tabelle1` (Nachrechnung der Tabelle 1 der Arbeit, 4000 Läufe je Zelle).
Alles ist bitgenau reproduzierbar (SplitMix64, feste Quantiltabelle): dieselben Läufe ergeben dieselben Zahlen."""

import argparse
import json
import sys
import time
from pathlib import Path

HIER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HIER))

import qrm_algorithm as A  # noqa: E402
import qrm_constants as C  # noqa: E402
import qrm_evaluation as ev  # noqa: E402


def rechne_fall(gueten: str, n: int, lam: float, sigma: float) -> list[dict]:
    lauf = A.simuliere(lam, sigma, C.GUETEN[gueten], n, C.TABELLEN_LAEUFE, C.TABELLEN_SEED)
    kv = A.kurven(lauf.verlauf)
    zeilen = []
    for q in C.TABELLEN_QS:
        if q > n:
            continue
        k = ev.kennzahlen(kv, q, n)
        zeilen.append({"q": q, "richtig": k["richtig"], "zeit": k["zeit"], "ohne": k["ohne"], "frist": k["frist"],
                       "abstand": k["abstand"], "se": k["se"]})
    return zeilen


def rechne_faelle(nur: str | None = None) -> dict:
    faelle = {}
    for gueten, n, lam, sigma in C.TABELLEN_FAELLE:
        schluessel = ev.fall_schluessel(lam, sigma, gueten, n)
        if nur and schluessel != nur:
            continue
        t0 = time.perf_counter()
        faelle[schluessel] = rechne_fall(gueten, n, lam, sigma)
        print(f"{schluessel}: {time.perf_counter() - t0:.0f} s", flush=True)
    return faelle


def rechne_fein() -> dict:
    """Wenig oder kein Nachahmen, Q = 30 bis 65 in Einerschritten (dort, wo das Raster der Hauptfälle zu grob ist)."""
    ergebnis = {}
    for gueten, n, lam, sigma in C.TABELLEN_FEIN_FAELLE:
        t0 = time.perf_counter()
        lauf = A.simuliere(lam, sigma, C.GUETEN[gueten], n, C.TABELLEN_LAEUFE, C.TABELLEN_SEED)
        kv = A.kurven(lauf.verlauf)
        zeilen = []
        for q in C.TABELLEN_FEIN_QS:
            k = ev.kennzahlen(kv, q, n)
            zeilen.append({"q": q, "richtig": k["richtig"], "zeit": k["zeit"], "ohne": k["ohne"], "frist": k["frist"], "abstand": k["abstand"], "se": k["se"]})
        ergebnis[ev.fall_schluessel(lam, sigma, gueten, n)] = zeilen
        print(f"fein {ev.fall_schluessel(lam, sigma, gueten, n)}: {time.perf_counter() - t0:.0f} s", flush=True)
    return ergebnis


def rechne_tabelle1() -> dict:
    """Je (σ, λ) die Anteile nach dem schwachen und dem strengen Kriterium der Arbeit (Güten der Arbeit, n = 200)."""
    ergebnis = {}
    for (sigma, lam) in C.TABELLE1_ARBEIT:
        t0 = time.perf_counter()
        lauf = A.simuliere(lam, sigma, C.GUETEN["schwer"], 200, C.TABELLE1_LAEUFE, C.TABELLE1_SEED)
        ergebnis[f"{sigma}/{lam}"] = ev.kriterien(lauf)
        print(f"Tabelle 1, sigma = {sigma}, lambda = {lam}: {time.perf_counter() - t0:.0f} s", flush=True)
    return ergebnis


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--teil", choices=("faelle", "tabelle1", "fein"), default=None)
    ap.add_argument("--fall", default=None, help="nur diesen Fall (Schlüssel wie in der Datei)")
    args = ap.parse_args()
    pfad = ev.TABELLEN
    teile = (args.teil,) if args.teil else ("faelle", "tabelle1", "fein")
    neu = {}
    if "faelle" in teile:
        neu["faelle"] = rechne_faelle(args.fall)
    if "fein" in teile:
        neu["fein"] = rechne_fein()
    if "tabelle1" in teile:
        neu["tabelle1"] = rechne_tabelle1()
    if args.check:
        alt = json.loads(pfad.read_text(encoding="utf-8"))
        abw = 0
        for teil, daten in neu.items():
            for schluessel, wert in daten.items():
                if json.loads(json.dumps(wert)) != alt[teil].get(schluessel):
                    abw += 1
                    print("ABWEICHUNG in", teil, schluessel)
            if not args.fall and set(daten) != set(alt[teil]):
                abw += 1
                print("ABWEICHUNG: Menge der Einträge in", teil)
        print(f"GESAMT: {abw} Abweichungen")
        return 1 if abw else 0
    daten = json.loads(pfad.read_text(encoding="utf-8")) if pfad.exists() and args.teil else {}
    daten["einstellung"] = {"laeufe": C.TABELLEN_LAEUFE, "seed": C.TABELLEN_SEED, "horizont": C.HORIZONT, "qs": list(C.TABELLEN_QS),
                            "tabelle1_laeufe": C.TABELLE1_LAEUFE, "tabelle1_seed": C.TABELLE1_SEED}
    daten.update(neu)
    pfad.write_text(json.dumps(daten, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("geschrieben:", pfad)
    return 0


if __name__ == "__main__":
    sys.exit(main())
