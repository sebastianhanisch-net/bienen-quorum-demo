"""Rechnet die feste Quantiltabelle der Normalverteilung neu und schreibt qrm_quantile.py (oder prüft sie).

    python tools/qrm_make_quantiles.py            # neu rechnen und schreiben
    python tools/qrm_make_quantiles.py --check    # neu rechnen und mit der Datei vergleichen (nichts schreiben)

Tabelle: z_i = Φ⁻¹((i + 0,5) / 4096), i = 0 … 4095. Die zweite Hälfte folgt aus der Symmetrie z_(4095−i) = −z_i, gespeichert wird nur die
erste. Gerechnet wird mit `decimal` (60 Stellen, Newton-Verfahren auf Φ(x) = ½ + φ(x)·Σ x^(2n+1)/(1·3·…·(2n+1))): reine Ganzzahlarithmetik, also auf
jeder Plattform dieselben Bits, ohne `math.log`, `math.exp` oder `math.erf` der C-Bibliothek. Die Tanzdauer ist dann q·exp(σ·z_i), aufgerundet."""

import decimal
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZIEL = ROOT / "qrm_quantile.py"
GROESSE = 4096
_CTX = decimal.Context(prec=60)
D = decimal.Decimal
PI = D("3.14159265358979323846264338327950288419716939937510582097494459")
SQRT_2PI = _CTX.sqrt(_CTX.multiply(D(2), PI))


def dichte(x: decimal.Decimal) -> decimal.Decimal:
    return _CTX.divide(_CTX.exp(_CTX.divide(_CTX.multiply(-x, x), D(2))), SQRT_2PI)


def verteilung(x: decimal.Decimal) -> decimal.Decimal:
    """Φ(x) über die Reihe von φ(x)·Σ x^(2n+1) / (2n+1)!!, für |x| ≤ 5 auf 60 Stellen genau."""
    term = x
    summe = x
    n = 0
    while abs(term) > D(10) ** -62:
        n += 1
        term = _CTX.divide(_CTX.multiply(term, _CTX.multiply(x, x)), D(2 * n + 1))
        summe = _CTX.add(summe, term)
    return _CTX.add(D("0.5"), _CTX.multiply(dichte(x), summe))


def quantil(p: decimal.Decimal) -> decimal.Decimal:
    x = D(statistics.NormalDist().inv_cdf(float(p)))          # nur der Startwert; das Ergebnis kommt aus der Newton-Rechnung
    for _ in range(6):
        x = _CTX.subtract(x, _CTX.divide(_CTX.subtract(verteilung(x), p), dichte(x)))
    return x


def rechne() -> list[float]:
    halb = GROESSE // 2
    return [float(quantil(_CTX.divide(D(2 * i + 1), D(2 * GROESSE)))) for i in range(halb)]


def quelltext(werte: list[float]) -> str:
    zeilen = ",\n    ".join(", ".join(repr(w) for w in werte[i:i + 4]) for i in range(0, len(werte), 4))
    return (
        '"""Feste Quantiltabelle der Standardnormalverteilung (erzeugt von tools/qrm_make_quantiles.py, nicht von Hand ändern).\n\n'
        "z_i = Φ⁻¹((i + 0,5) / 4096) für i = 0 … 2047; die zweite Hälfte der Tabelle ist die gespiegelte: z_(4095−i) = −z_i.\n"
        'Gerechnet mit `decimal`, also auf jeder Plattform dieselben Bits."""\n\n'
        f"GROESSE = {GROESSE}\n\n"
        "ERSTE_HAELFTE = (\n    " + zeilen + ",\n)\n"
    )


def main() -> int:
    neu = quelltext(rechne())
    if "--check" in sys.argv[1:]:
        alt = ZIEL.read_text(encoding="utf-8") if ZIEL.is_file() else ""
        print(f"GESAMT: {0 if neu == alt else 1} Abweichungen")
        return 0 if neu == alt else 1
    ZIEL.write_text(neu, encoding="utf-8", newline="\n")
    print(f"geschrieben: {ZIEL.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
