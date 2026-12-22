"""Kern der Demo (nur numpy): Nistplatzwahl eines Bienenschwarms nach List, Elsholtz, Seeley (2009) und die Quorum-Regel.

Modell (aus der Arbeit): n Kundschafterinnen, k Orte mit Güten q_j. Wer nicht tanzt, findet Ort j mit der Wahrscheinlichkeit
(1 − λ)·π_j + λ·f_j (f_j: Anteil aller Kundschafterinnen, die gerade für j tanzen; j = 0: kein Ort) und tanzt dann q_j·exp(σ·z) Schritte;
ein Tanz endet, sobald die verbleibende Dauer nicht mehr über 1 liegt, dauert also aufgerundet so viele Schritte. Danach ruht die Tänzerin einen Schritt.
Die Quorum-Regel ist NICHT aus der Arbeit, sondern unsere Ergänzung: der Schwarm handelt, sobald erstmals Q Kundschafterinnen für denselben Ort tanzen.

Zufall nur über SplitMix64, zählerbasiert: Lauf r hat den Schlüssel `key[r]`, die c-te Zahl ist der c-te Ausgang eines SplitMix64 mit dem Startzustand `key[r]`.
Im Schritt s ordnen wir die freien Kundschafterinnen (die im Schritt s − 1 nicht tanzen) durch und nennen die i-te „Nummer i“. Für die Ortswahl der Nummern 2j und
2j + 1 dient der Ausgang mit dem Zähler (s − 1)·⌈n/2⌉ + j (obere und untere 32 Bit); die Dauer einer Tänzerin kommt aus dem Ausgang mit dem Zähler
DAUER_ZAEHLER + (s − 1)·n + i (untere 12 Bit als Index in die feste Quantiltabelle der Normalverteilung, `qrm_quantile`). Nichts davon hängt von
`math.log`, `numpy.log` oder anderen Bibliotheksfunktionen ab, die zwischen Windows und Linux in der letzten Stelle abweichen.

Weil alle freien Kundschafterinnen gleich behandelt werden, genügt der Zustand „Zahl der Tänzerinnen je Ort“ plus eine Liste, wann Tänze enden: Das ist dasselbe
Modell wie eine Schleife über jede einzelne Kundschafterin (`tests/test_oracle_bienen_quorum.py` rechnet genau so, Bit für Bit gleich)."""

from dataclasses import dataclass

import numpy as np

import qrm_constants as C
import qrm_quantile as QT

GAMMA = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S32 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(32)
_UNTEN32 = np.uint64(0xFFFFFFFF)
INDEX_MASK = np.uint64((1 << C.INDEX_BITS) - 1)
SKALA = float(1 << 32)
TAB = 1 << C.INDEX_BITS          # Länge der Quantiltabelle
DAUER_ZAEHLER = 1 << 20          # Zähler der Dauer-Zahlen: weit über allen Zählern der Ortswahl (höchstens HORIZONT · ⌈n/2⌉ < 2^18)


def mix64(z: np.ndarray) -> np.ndarray:
    """Ausgabefunktion von SplitMix64 auf uint64-Feldern (Überlauf ist gewollt). Rechnet auf einer Kopie, aber in place: schneller als lauter Zwischenfelder."""
    z = np.array(z, dtype=np.uint64)
    t = np.empty_like(z)
    with np.errstate(over="ignore"):
        np.right_shift(z, _S30, out=t)
        z ^= t
        z *= _M1
        np.right_shift(z, _S27, out=t)
        z ^= t
        z *= _M2
        np.right_shift(z, _S31, out=t)
        z ^= t
    return z


def zufallszahl(schluessel, zaehler) -> np.ndarray:
    """Die `zaehler`-te Zahl (ab 0) des SplitMix64-Stroms mit dem Startzustand `schluessel`; entspricht `SplitMix64(schluessel)` nach `zaehler` Aufrufen.
    Beide Argumente werden gemeinsam gesendet (Broadcasting)."""
    with np.errstate(over="ignore"):
        return mix64((np.asarray(zaehler, dtype=np.uint64) + np.uint64(1)) * GAMMA + np.asarray(schluessel, dtype=np.uint64))


def laufschluessel(seed: int, laeufe: int) -> np.ndarray:
    """Ein Schlüssel je Lauf: der Ausgang von SplitMix64 zum Zustand seed·2³² + r (verschiedene Läufe und verschiedene Zufalls-Seeds geben verschiedene Ströme)."""
    with np.errstate(over="ignore"):
        return mix64(np.uint64(seed) * np.uint64(1 << 32) + np.arange(laeufe, dtype=np.uint64))


def normalquantile() -> np.ndarray:
    """Die feste Tabelle z_i = Φ⁻¹((i + 0,5)/4096), i = 0 … 4095 (zweite Hälfte gespiegelt)."""
    halb = np.array(QT.ERSTE_HAELFTE)
    return np.concatenate([halb, -halb[::-1]])


def dauer_tabelle(gueten, sigma: float) -> np.ndarray:
    """Zeile j (1 … k): Dauer in Schritten für jeden Tabellenindex, aufgerundet, mindestens 1 und höchstens HORIZONT. Zeile 0 (kein Ort) ist 0."""
    z = normalquantile()
    zeilen = [np.zeros(len(z), dtype=np.int64)]
    for q in gueten:
        zeilen.append(np.clip(np.ceil(q * np.exp(sigma * z)), 1, C.HORIZONT).astype(np.int64))
    return np.stack(zeilen)


def wahl_schwellen(zahl: np.ndarray, n: int, lam: float, k: int) -> np.ndarray:
    """Obergrenzen der Ortswahl als ganze Zahlen von 0 bis 2³²: Ort j wird gewählt, wenn die Zufallszahl (32 Bit) unter der j-ten Grenze liegt.
    Wahrscheinlichkeit von Ort j (j = 0 … k): (1 − λ)·π_j + λ·zahl_j / n mit π_j = PI_ORT für j ≥ 1 und π_0 = 1 − k·PI_ORT. Zurückgegeben: die k Grenzen
    (Ende von Ort 0, …, Ende von Ort k − 1); eine Zahl, die keine Grenze unterschreitet, wählt Ort k."""
    pi = np.full(k + 1, C.PI_ORT)
    pi[0] = 1.0 - k * C.PI_ORT
    p = (1.0 - lam) * pi + lam * (zahl / n)
    kum = np.cumsum(p, axis=1)[:, :k]
    return np.minimum(np.floor(kum * SKALA), SKALA).astype(np.uint64)


def waehle_ort(u: np.ndarray, schwellen: np.ndarray) -> np.ndarray:
    """Ort 0 … k zu den 32-Bit-Zahlen `u` (je eine Zeile `schwellen`): die Zahl der Grenzen, die `u` nicht unterschreitet."""
    return (u[:, None] >= schwellen).sum(axis=1)


@dataclass(frozen=True)
class Lauf:
    verlauf: np.ndarray       # (HORIZONT, Läufe, k): Tänzerinnen je Schritt und Ort; Schritt 0 ist der Start ohne Tänze
    n: int
    gueten: tuple


def simuliere(lam: float, sigma: float, gueten, n: int, laeufe: int, seed: int) -> Lauf:
    """Alle Läufe zugleich. Ort k (der letzte) ist der beste, wenn die Güten aufsteigend stehen."""
    k = len(gueten)
    paare = (n + 1) // 2
    dauer = dauer_tabelle(gueten, sigma).ravel()                      # Zeile j beginnt bei j · TAB
    schluessel = laufschluessel(seed, laeufe)
    zahl = np.zeros((laeufe, k + 1), dtype=np.int64)
    zahl[:, 0] = n
    verlauf = np.zeros((C.HORIZONT, laeufe, k), dtype=np.int16)
    # Laufende Tänze: Schritt, in dem die Tänzerin wieder ruht, und Lauf · (k + 1) + Ort. Ein fester Speicher, der selten aufgeräumt wird.
    kapazitaet = laeufe * max(n, 16)
    pool_ende = np.zeros(kapazitaet, dtype=np.int16)
    pool_ort = np.zeros(kapazitaet, dtype=np.int32)
    belegt = 0
    for s in range(1, C.HORIZONT):
        frei = n - zahl[:, 1:].sum(axis=1)                                 # im Schritt s − 1 nicht tanzend (auch die gerade ruhenden)
        schwellen = wahl_schwellen(zahl, n, lam, k)
        spalten = 2 * ((int(frei.max()) + 1) // 2)
        roh = zufallszahl(schluessel[:, None], (s - 1) * paare + np.arange(spalten // 2)[None, :])
        u = np.empty((laeufe, spalten), dtype=np.uint64)
        u[:, 0::2] = roh >> _S32
        u[:, 1::2] = roh & _UNTEN32
        tanzt = (u >= schwellen[:, :1]) & (np.arange(spalten)[None, :] < frei[:, None])      # nicht Ort 0 und wirklich frei
        lauf, nummer = np.nonzero(tanzt)
        ort_alle = 1 + (u[:, :, None] >= schwellen[:, None, 1:]).sum(axis=2)   # Ort 1 + Zahl der übrigen Grenzen, die die Zufallszahl nicht unterschreitet
        ort = ort_alle[lauf, nummer].astype(np.int64)
        wuerfel = zufallszahl(schluessel.take(lauf), DAUER_ZAEHLER + (s - 1) * n + nummer)
        d = dauer.take(ort * TAB + (wuerfel & INDEX_MASK).astype(np.int64))
        code = (lauf * (k + 1) + ort).astype(np.int32)
        neu = np.bincount(code, minlength=laeufe * (k + 1)).reshape(laeufe, k + 1)
        aus = np.bincount(pool_ort[:belegt].take(np.flatnonzero(pool_ende[:belegt] == s)), minlength=laeufe * (k + 1)).reshape(laeufe, k + 1)
        zahl[:, 1:] += neu[:, 1:] - aus[:, 1:]
        zahl[:, 0] = n - zahl[:, 1:].sum(axis=1)
        verlauf[s] = zahl[:, 1:]
        if belegt + len(code) > kapazitaet:                                # aufräumen: nur Tänze, die noch laufen
            bleibt = np.flatnonzero(pool_ende[:belegt] > s)
            pool_ende[:len(bleibt)] = pool_ende[bleibt]
            pool_ort[:len(bleibt)] = pool_ort[bleibt]
            belegt = len(bleibt)
            if belegt + len(code) > kapazitaet:                            # kommt bei n Kundschafterinnen je Lauf nicht vor (höchstens n laufen zugleich)
                raise RuntimeError("Speicher der laufenden Tänze zu klein")
        pool_ende[belegt:belegt + len(code)] = np.minimum(s + d, C.HORIZONT)
        pool_ort[belegt:belegt + len(code)] = code
        belegt += len(code)
    return Lauf(verlauf, n, tuple(gueten))


# ---------------------------------------------------------------- Entscheidungsregeln

def bester_vorn(verlauf: np.ndarray) -> np.ndarray:
    """(Schritte, Läufe): hat der beste Ort (der letzte) strikt mehr Tänzerinnen als jeder andere? Ein Gleichstand zählt nicht als richtig."""
    return verlauf[:, :, -1] > verlauf[:, :, :-1].max(axis=2, initial=0)


def erste_ueberschreitung(verlauf: np.ndarray, q: int) -> np.ndarray:
    """Je Lauf der erste Schritt, in dem ein Ort mindestens q Tänzerinnen hat; HORIZONT, wenn das nie geschieht."""
    ueber = verlauf.max(axis=2) >= q
    return np.where(ueber.any(axis=0), np.argmax(ueber, axis=0), C.HORIZONT)


def entscheidungsschritt(erste: np.ndarray) -> np.ndarray:
    """Ohne Quorum entscheidet der letzte Schritt (HORIZONT − 1), nach dem Ort mit den meisten Tänzerinnen."""
    return np.minimum(erste, C.HORIZONT - 1)


@dataclass(frozen=True)
class Kurven:
    """Alle Q zugleich: `richtig[q]`, `zeit[q]`, `ohne[q]` für q = 0 … QMAX (q = 0 unbenutzt, NaN); `frist[s]`: richtig bei fester Frist s."""
    richtig: np.ndarray
    zeit: np.ndarray
    ohne: np.ndarray
    frist: np.ndarray
    vorn: np.ndarray          # (Schritte, Läufe) wie `bester_vorn`
    erste: np.ndarray         # (QMAX + 1, Läufe) erster Schritt mit mindestens q Tänzerinnen (HORIZONT: nie)


def kurven(verlauf: np.ndarray, qmax: int = C.Q_MAX) -> Kurven:
    """Quorum-Regel für alle Q = 1 … qmax in einem Durchgang: Der laufende Höchststand RM[s] ist nicht fallend, der erste Schritt mit RM ≥ q ist die Zahl der Schritte mit RM < q."""
    schritte, laeufe, _ = verlauf.shape
    vorn = bester_vorn(verlauf)
    hoechst = np.maximum.accumulate(verlauf.max(axis=2), axis=0).astype(np.int64)           # (Schritte, Läufe)
    breite = qmax + 2
    zaehl = np.bincount((np.arange(laeufe)[None, :] * breite + np.minimum(hoechst, qmax + 1)).ravel(), minlength=laeufe * breite)
    kum = np.cumsum(zaehl.reshape(laeufe, breite), axis=1)                                  # kum[r, v]: Schritte mit RM ≤ v
    erste = np.full((qmax + 1, laeufe), schritte, dtype=np.int64)
    erste[1:] = kum[:, :qmax].T                                                              # Schritte mit RM < q = kum[q − 1]
    entscheid = np.minimum(erste, schritte - 1)
    lauf = np.arange(laeufe)[None, :]
    treffer = vorn[entscheid, lauf]
    richtig = treffer.mean(axis=1)
    zeit = entscheid.mean(axis=1)
    ohne = (erste >= schritte).mean(axis=1)
    for a in (richtig, zeit, ohne):
        a[0] = np.nan
    return Kurven(richtig, zeit, ohne, vorn.mean(axis=1), vorn, erste)


def frist_gleicher_dauer(kv: Kurven, q: int) -> dict:
    """Feste Frist mit derselben mittleren Dauer wie die Quorum-Regel zu q.

    Die mittlere Dauer ist keine ganze Zahl; die Frist ist deshalb eine Mischung aus den beiden benachbarten ganzen Fristen, mit dem Gewicht `a` auf der
    größeren (Frist T = unten mit Wahrscheinlichkeit 1 − a, unten + 1 mit a): ihre mittlere Dauer ist genau die der Quorum-Regel. Beide Regeln werden an
    denselben Läufen ausgewertet, die Differenz ist also ein gepaarter Vergleich; `abstand_se` ist der Standardfehler dieser Differenz."""
    schritte, laeufe = kv.vorn.shape
    zeit = float(kv.zeit[q])
    unten = int(np.floor(zeit))
    oben = min(unten + 1, schritte - 1)
    a = zeit - unten if oben > unten else 0.0
    frist_je_lauf = (1.0 - a) * kv.vorn[unten] + a * kv.vorn[oben]
    quorum_je_lauf = kv.vorn[np.minimum(kv.erste[q], schritte - 1), np.arange(laeufe)].astype(float)
    diff = quorum_je_lauf - frist_je_lauf
    return {"frist": float(frist_je_lauf.mean()), "quorum": float(quorum_je_lauf.mean()), "abstand": float(diff.mean()),
            "abstand_se": float(diff.std(ddof=1) / np.sqrt(laeufe)) if laeufe > 1 else 0.0, "unten": unten, "oben": oben, "gewicht_oben": a}
