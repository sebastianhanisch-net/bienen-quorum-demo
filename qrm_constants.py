"""Konstanten: Regler-Grenzen, feste Annahmen der Simulation, Farben und Presets."""

# Regler. Kosten am Maximum (n = 300, 2400 Läufe): je Schritt höchstens n Zufallszahlen je Lauf, also O(Schritte · Läufe · n) = 300 · 2400 · 300.
N_MIN, N_MAX, DEFAULT_N = 50, 300, 200               # Zahl der Kundschafterinnen
Q_MIN, Q_MAX, DEFAULT_Q = 5, 300, 100                # Quorum: so viele tanzen für denselben Ort, dann handelt der Schwarm
LAM_MIN, LAM_MAX, DEFAULT_LAM = 0.0, 0.95, 0.8       # Nachahmen: Gewicht der Tänze der anderen (λ = 1 findet nie einen Ort, deshalb nicht wählbar)
SIGMA_MIN, SIGMA_MAX, DEFAULT_SIGMA = 0.0, 1.0, 0.2  # Ungenauigkeit der Güteschätzung (Streuung des Faktors exp(σ·z))
SEED_MAX, DEFAULT_SEED = 999999, 7

# Feste Annahmen nach List, Elsholtz, Seeley (2009)
HORIZONT = 300                                       # Zeitpunkte 1 … 300 der Arbeit; Zeitpunkt 1 ist der Start ohne Tänzerinnen, also 299 Schritte
PI_ORT = 0.05                                        # Wahrscheinlichkeit, ohne fremde Tänze einen bestimmten Ort zu finden (je Ort)
GUETEN = {"schwer": (3.0, 5.0, 7.0, 9.0, 10.0), "klar": (3.0, 4.0, 5.0, 6.0, 10.0)}   # „schwer“ ist die Wahl der Arbeit
GUETEN_NAMEN = {"schwer": "schwer (Güten 3, 5, 7, 9, 10)", "klar": "klar (Güten 3, 4, 5, 6, 10)"}
DEFAULT_GUETEN = "schwer"
LAEUFE_WAHL = (300, 600, 1200, 2400)                 # Läufe je Einstellung in der App (nur Wiederholungen mit anderem Zufall): mehr = genauer, langsamer
DEFAULT_LAEUFE = 600
INDEX_BITS = 12                                      # die Tanzdauer wird mit 12 Zufallsbits in der Quantiltabelle (4096 Werte) gewählt

# Messreihen (tools/qrm_make_tables.py): feste Einstellungen, viele Läufe
TABELLEN_LAEUFE = 20000
TABELLEN_SEED = 50000
TABELLEN_FAELLE = (                                  # (Güten, n, λ, σ)
    ("schwer", 200, 0.5, 0.2), ("schwer", 200, 0.8, 0.2), ("schwer", 200, 0.9, 0.2), ("schwer", 200, 0.2, 0.2),
    ("schwer", 200, 0.5, 1.0), ("schwer", 200, 0.8, 1.0),
    ("klar", 200, 0.5, 0.2), ("klar", 200, 0.8, 0.2),
    ("schwer", 100, 0.8, 0.2),                       # halber Schwarm: das Quorum hängt an der Schwarmgröße
)
TABELLEN_FEIN_FAELLE = (("schwer", 200, 0.0, 0.2), ("schwer", 200, 0.0, 0.0), ("schwer", 200, 0.1, 0.2))   # wenig oder kein Nachahmen: Q Schritt für Schritt
TABELLEN_FEIN_QS = tuple(range(30, 66))
TABELLEN_QS = (20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140, 160)   # je Fall nur die Q, die höchstens so groß wie der Schwarm sind

# Nachrechnung der Tabelle 1 aus List, Elsholtz, Seeley (2009): (σ, λ), Läufe je Zelle; Werte der Arbeit: (streng, schwach) von 250 Läufen
TABELLE1_LAEUFE = 4000
TABELLE1_SEED = 60000
TABELLE1_ARBEIT = {(0.2, 0.8): (246, 250), (0.2, 0.5): (104, 226), (0.2, 0.2): (11, 176), (1.0, 0.8): (199, 237), (1.0, 0.5): (94, 220), (1.0, 0.2): (7, 190)}
TABELLE1_ARBEIT_LAEUFE = 250

COLOR_QUORUM = "#B8860B"
COLOR_FRIST = "#4c78a8"
COLOR_BESTER = "#2F6B65"
COLOR_ORTE = ("#9a9a9a", "#bdb76b", "#d2a679", "#c97b63", "#2F6B65")   # Ort 1 … 5, der beste zuletzt

PRESET_STANDARD = "Voreinstellung (Q 100)"
PRESET_SCHNELL = "Schnell und ungenau (Q 40)"
PRESET_SORGFAELTIG = "Sorgfältig (Q 140)"
PRESET_ZU_HOCH = "Quorum zu hoch (λ 0,5, Q 150)"
PRESET_ZERSTREUT = "Wenig Nachahmen (λ 0,2)"
PRESET_KLAR = "Klarer Unterschied der Orte"


def _preset(q=DEFAULT_Q, lam=DEFAULT_LAM, sigma=DEFAULT_SIGMA, gueten=DEFAULT_GUETEN, n=DEFAULT_N, laeufe=DEFAULT_LAEUFE, seed=DEFAULT_SEED):
    return {"n": n, "q": q, "lam": lam, "sigma": sigma, "gueten": gueten, "laeufe": laeufe, "seed": seed}


PRESETS = {
    PRESET_STANDARD: _preset(),
    PRESET_SCHNELL: _preset(q=40),
    PRESET_SORGFAELTIG: _preset(q=140),
    PRESET_ZU_HOCH: _preset(q=150, lam=0.5),
    PRESET_ZERSTREUT: _preset(q=60, lam=0.2),
    PRESET_KLAR: _preset(q=50, lam=0.5, gueten="klar"),
}
PRESET_HELP = {
    PRESET_STANDARD: "200 Kundschafterinnen, Güten 3, 5, 7, 9, 10, der Schwarm folgt den Tänzen stark (λ 0,8), schätzt die Güte recht genau (σ 0,2).",
    PRESET_SCHNELL: "Schon bei 40 von 200 entscheidet der Schwarm: sehr schnell, aber kaum besser als Raten (Messreihe: 22,8 % richtig, Raten: 20 %).",
    PRESET_SORGFAELTIG: "140 von 200 müssen für denselben Ort tanzen: fast immer der beste Ort (Messreihe: 98,6 %), aber viel später.",
    PRESET_ZU_HOCH: "Das Quorum wird meist nie erreicht (Messreihe bei Q 140: in 98,7 % der Läufe). Dann zählt der Ort mit den meisten Tänzerinnen nach 299 Schritten.",
    PRESET_ZERSTREUT: "Wenige folgen den Tänzen: Der Schwarm entscheidet später, trifft bei Q = 60 aber oft den besten Ort (Messreihe: 80,8 %); viel höhere Q werden kaum erreicht.",
    PRESET_KLAR: "Der beste Ort ist deutlich besser als alle anderen (Güte 10 gegen 6): schon ein kleines Quorum trifft hier oft richtig (Messreihe bei Q = 50: 70,1 %).",
}
