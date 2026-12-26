# Quorum der Bienen – wann entscheidet der Schwarm? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-bienen-quorum-demo.streamlit.app/)**

Stück der **Koordinationsspiele: von Gleichwahl bis Kaskade** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Ein Bienenschwarm sucht eine Wohnung: Kundschafterinnen tanzen für Orte, wer nichts weiß, folgt oft den Tänzen. Gerechnet wird das Modell von List, Elsholtz, Seeley (2009).
Die Demo ergänzt eine **Quorum-Regel** (der Schwarm handelt, sobald Q Kundschafterinnen für denselben Ort tanzen; eine Vereinfachung, siehe unten) und fragt, wie schnell und wie richtig der Schwarm damit entscheidet,
und ob das mehr bringt als eine feste Frist mit derselben mittleren Dauer.

## Warum dieses Problem

Eine Gruppe ohne Anführer muss sich auf eine Möglichkeit festlegen, ohne dass einer alle Möglichkeiten kennt. Wann ist „genug“ Zustimmung da? Zu früh festgelegt: falsche Wahl.
Zu spät: Zeit verloren. Das Quorum ist eine einfache Antwort; sein Zahlenwert Q verschiebt Tempo und Genauigkeit.

**Was schon bekannt ist, und was unsere Regel davon abweicht.** Seeley und Visscher (2003; Zusammenfassung und Diskussion gelesen) fanden bei vier Schwärmen mit zwei Nistkästen: Einigkeit unter den Tänzerinnen war für den Beginn
der Flugvorbereitung weder nötig noch ausreichend; ein Anwachsen auf 10 bis 15 oder mehr Kundschafterinnen **am Nistkasten** ging ihm regelmäßig voraus (nach ihren Worten „may be true“, also vorsichtig).
Das echte Quorum wird demnach **am Nistplatz** gemessen, nicht an den Tänzen; die Quorumgröße könnte nach ihnen fest und von der Schwarmgröße unabhängig sein (Vermutung der Autoren). **Unsere Regel zählt stattdessen Tänzerinnen und ist eine Vereinfachung,** weil das Modell von List u. a. keine Besuche
am Nistplatz kennt; die Zahlen für Q hier (20 bis 160 von 200) sind mit „10 bis 15“ nicht vergleichbar. Seeley und Visscher vermuten außerdem, dass die Quorumhöhe zwischen Genauigkeit (großes Quorum) und Tempo (kleines Quorum) abwägt.
Dasselbe ist nach ihrem Titel das Thema von Passino und Seeley (2006); **diese Arbeit wurde nicht gelesen** (weder Zusammenfassung noch Volltext abrufbar). Neu ist hier nichts als die Nachrechnung im Modell von List u. a. mit einem
gepaarten Vergleich gegen eine Frist gleicher mittlerer Dauer.

## Modell

* **Schwarm:** n = 200 Kundschafterinnen (Regler 50 bis 300), 5 Orte mit den Güten 3, 5, 7, 9, 10 („schwer“, wie in der Arbeit) oder 3, 4, 5, 6, 10 („klar“); die Orte sind aufsteigend, der letzte ist der beste.
  Zeitpunkte 1 bis 300; zum Zeitpunkt 1 tanzt niemand, es folgen 299 Schritte.
* **Wahl:** Wer im Schritt davor nicht getanzt hat, wählt Ort j mit der Wahrscheinlichkeit (1 − λ)·π_j + λ·f_j. π_j = 0,05 je Ort, π_0 = 0,75 (kein Ort);
  f_j ist der Anteil **aller** n Kundschafterinnen, die für j tanzen (f_0: die, die nicht tanzen). λ ist das Nachahmen (Regler 0 bis 0,95).
* **Dauer:** Ein Tanz für Ort j dauert q_j·exp(σ·z) mit z aus der Standardnormalverteilung, σ ist die Ungenauigkeit (Regler 0 bis 1). **Aufgerundet:** In der Arbeit endet ein Tanz, sobald die verbleibende
  Dauer d nicht mehr über 1 liegt (Regel „d > 1: d − 1, sonst Ruhe“), er dauert also ⌈D⌉ Schritte; danach folgt ein Schritt ohne Tanz, dann wählt die Kundschafterin neu.
  Die Arbeit mischt außerdem mit der Wahrscheinlichkeit μ eine Dauer nach der besten Güte bei; μ = 0 wie in ihren Hauptergebnissen, hier nicht abgebildet.
* **Quorum (unsere Ergänzung und Vereinfachung):** Die Arbeit erwähnt das Quorum und bildet es durch zwei Kriterien am letzten Zeitpunkt ab (siehe unten); die Stoppregel „sobald Q tanzen“ und der Vergleich mit der Frist stammen von uns. Der Schwarm handelt im ersten Schritt, in dem Q Kundschafterinnen für denselben Ort tanzen. Gelingt das nie, entscheidet nach Schritt 299 der Ort mit den meisten Tänzerinnen.
  **Richtig** heißt: der beste Ort hat dann strikt mehr Tänzerinnen als jeder andere (ein Gleichstand zählt als falsch, bei beiden Regeln).
* **Feste Frist gleicher Dauer:** Der Schwarm wartet T Schritte und nimmt die Mehrheit. Die mittlere Dauer des Quorums ist keine ganze Zahl; T ist deshalb ⌊τ⌋ mit der Wahrscheinlichkeit 1 − a und ⌊τ⌋ + 1 mit a (a = Nachkommaanteil),
  so dass die mittlere Dauer genau die des Quorums ist. Beide Regeln werden an **denselben Läufen** ausgewertet; der Unterschied hat einen Standardfehler aus den Paaren.

## Methodik

* **Die Regler rechnen live;** nur die Messreihen weiter unten und die Quantiltabelle sind vorgerechnet. Die Kundschafterinnen sind austauschbar; der Zustand ist die Zahl der Tänzerinnen je Ort plus eine Liste, wann Tänze enden. Alle Läufe werden zugleich in NumPy gerechnet
  (keine neue Bibliothek). Q ändert nur die Auswertung, nicht die Läufe: eine Simulation (laufender Höchststand der Tänzerinnen je Lauf) liefert alle Q auf einmal.
* **Zufall nur über SplitMix64, zählerbasiert:** Lauf r hat den Schlüssel SplitMix64(Zufalls-Seed·2³² + r); die c-te Zahl des Laufs ist der c-te Ausgang des Stroms mit diesem Schlüssel. Daher hängt ein Lauf nicht davon ab,
  wie viele Läufe zugleich gerechnet werden (getestet). Die Ortswahl nimmt 32 Bit, die Dauer 12 Bit als Index in eine **feste Tabelle der Normalverteilung** (4096 Quantile Φ⁻¹((i + 0,5)/4096), mit 60 Stellen gerechnet,
  `qrm_quantile.py`, `tools/qrm_make_quantiles.py --check`). Kein `log` und kein `cos` aus der Bibliothek, deshalb (zu erwarten) dieselben Zahlen auf jedem Rechner; bisher nur unter Windows gelaufen, ein Linux-Lauf (CI) steht aus. Die Tabelle ist eine kleine Näherung der Normalverteilung (4096 Stufen).
  Die Aufrundung ist von der Bibliotheks-`exp` unabhängig, solange kein q·exp(σz) fast genau eine ganze Zahl ist; für σ von 0,1 bis 1 (Schritt 0,1) und beide Güten liegt keiner der Werte näher als 1e-9 (relativ) daran (getestet); bei σ = 0 ist `exp` exakt 1.
* **Messreihen:** je Fall 20 000 Läufe, Zufalls-Seed 50 000, Q = 20 bis 160 (`qrm_tables.json`, `tools/qrm_make_tables.py`); dazu eine feine Reihe für wenig oder kein Nachahmen (λ 0 und 0,1) mit Q = 30 bis 65 in Einerschritten.
  `--check` rechnet alles neu (rund 30 Minuten auf einem belasteten Rechner). In der App rechnen die Regler live mit 300 bis 2400 Läufen (Voreinstellung 600).

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen kommen aus `qrm_tables.json` und werden in `tests/test_claims.py` geprüft. n = 200 und die Güten der Arbeit, wo nichts anderes steht; „Raten“ trifft den besten Ort in 20 % (ein Ort aus fünf).
Die Standardfehler der Prozentzahlen liegen bei höchstens 0,4 Punkten; für die Unterschiede zur Frist steht der Standardfehler der gepaarten Differenz dabei.
**Gültigkeitsbereich:** Die Hauptmessreihen decken λ von 0,2 bis 0,9 ab (σ 0,2 und 1, Güten schwer und klar, n 200 und 100). Bei wenig oder gar keinem Nachahmen (λ 0 bis 0,1) kann die feste Frist deutlich besser sein; das steht in der letzten Zeile der Tabelle.

| Frage | Befund |
|---|---|
| Was bringt ein höheres Q? (λ 0,8, σ 0,2) | Q = 20, 60, 100, 140: 19,3 / 38,6 / 80,4 / 98,6 % richtig nach 3,7 / 8,6 / 35,7 / 111,2 Schritten. In dieser Reihe steigen mit jedem Q von 20 bis 160 Genauigkeit und Dauer; bei anderem λ nicht durchgehend (siehe unten). |
| Ab wann hilft das Quorum überhaupt? | Bei Q = 20 und 30 (zehn bis 15 Prozent des Schwarms) höchstens 27 % richtig, in allen acht Fällen bei n = 200. Vermutlich ist das Quorum dort erreicht, bevor sich ein Ort durchgesetzt hat (nicht gesondert geprüft). |
| Schlägt das Quorum die feste Frist gleicher Dauer? (im gemessenen Raster, λ 0,2 bis 0,9) | Von 105 gemessenen Kombinationen aus Fall und Q zählen 89 (ohne die, in denen das Quorum in mindestens der Hälfte der Läufe nie erreicht wird): in 86 ist das Quorum erkennbar besser (Unterschied über zwei Standardfehler), in 2 nicht erkennbar verschieden, in 1 erkennbar schlechter. Oft ist der Vorsprung klein: bei 19 der 86 unter 1 Punkt, bei 47 unter 5 Punkten, im Median 4,7 Punkte. In der Voreinstellung bei Q = 100: 80,4 gegen 71,0 %, +9,4 Punkte (±0,24). Der größte Vorsprung sind 14,9 Punkte (±0,36; λ 0,2, Q = 70, dort bei 21,6 % der Läufe ohne Quorum). |
| Die einzige Ausnahme im Raster | λ 0,2, σ 0,2, Q = 50: 58,4 gegen 62,7 %, −4,3 Punkte (±0,29). Warum das Quorum hier gegen die Frist verliert, wurde nicht untersucht. Außerhalb des Rasters, bei wenig oder gar keinem Nachahmen, gibt es deutlich größere Ausnahmen (nächste Zeile). |
| Wo die feste Frist deutlich besser ist (wenig oder kein Nachahmen, Q in Einerschritten) | λ 0, σ 0,2: bei Q = 41 bis 43 ist die Frist erkennbar besser, am meisten bei Q = 43: 57,2 gegen 69,3 %, −12,2 Punkte (±0,36). λ 0, σ 0: bei Q = 43 bis 45, am meisten bei Q = 44: 48,4 gegen 82,3 %, −33,8 Punkte (±0,33). λ 0,1, σ 0,2: bei Q = 45 bis 48, am meisten bei Q = 47: −8,1 Punkte (±0,32). Daneben stehen Q mit großem Vorsprung für das Quorum (λ 0, σ 0,2, Q = 50: +17,3 Punkte). Das Bild hängt also stark von Q ab; warum die Frist bei Q um 43 so gut ist, wurde nicht untersucht. |
| Was ändert das Nachahmen? (Q = 100, σ 0,2) | Von λ 0,5 über 0,8 bis 0,9 wird der Schwarm bei gleichem Q schneller und ungenauer: λ 0,5: 98,1 % nach 95,2 Schritten; λ 0,8: 80,4 % nach 35,7; λ 0,9: 66,4 % nach 27,0. Bei λ 0,2 wird Q = 100 nie erreicht (75,0 % richtig nach 299 Schritten, die Mehrheit am Ende). |
| Was ändert die Ungenauigkeit? (λ 0,8, Q = 100) | σ 1 statt 0,2: 75,1 statt 80,4 %, nach 68,5 statt 35,7 Schritten. |
| Was, wenn Q zu hoch ist? | Bei λ 0,5 wird Q = 140 in 98,7 % der Läufe nie erreicht; dann entscheidet die Mehrheit nach Schritt 299: 94,4 % richtig, von der Frist nicht erkennbar verschieden (Unterschied −0,1 Punkte, Standardfehler 0,09). Q = 160 wird in keinem der 20 000 Läufe erreicht. Bei λ 0,2 wird Q = 90 in 99,7 % der Läufe nie erreicht, ab Q = 100 in über 99,99 %; dort 75,0 % richtig. Die Genauigkeit steigt also nicht immer mit Q: λ 0,5: Q = 100, 120, 140 geben 98,1, 96,2, 94,4 %; λ 0,2: Q = 70, 80, 90 geben 90,3, 77,4, 75,0 %. |
| Hilft ein klarer Unterschied der Orte? | Klare Güten (10 gegen 6), λ 0,8: Q = 60 gibt 61,3 % (schwere Güten: 38,6 %); Q = 100 gibt 99,0 % nach 18,7 Schritten (schwer: 80,4 % nach 35,7). Der größte Vorsprung gegen die Frist ist hier 14,2 Punkte (±0,31) bei Q = 60. Bei λ 0,5 gibt Q = 50 70,1 %, erst Q = 70 gibt 98,9 %. |
| Hängt Q an der Schwarmgröße? | Ja. Bei n = 100 (λ 0,8, σ 0,2) gibt Q = 60 77,3 % nach 49,5 Schritten (n = 200: 38,6 % nach 8,6); Q = 100 = n wird in keinem der 20 000 Läufe erreicht (97,5 % richtig nach der Mehrheit). Bei anderen Einstellungen kann Q = n erreicht werden (n = 50, λ 0,95, σ 1: in über der Hälfte der Läufe, getestet); Q über n nie. Q ist eine Anzahl, kein Anteil. |

## Nachrechnung der Tabelle 1 der Arbeit und eine offene Abweichung

Die Arbeit nennt in ihrer Tabelle 1 (250 Läufe je Zelle) den Anteil der Läufe, die nach 300 Zeitpunkten den besten Ort gewählt haben, nach einem **schwachen** Kriterium (der beste Ort hat strikt die meisten Tänzerinnen)
und einem **strengen** (außerdem mehr als doppelt so viele wie der zweitbeste Ort, und mehr als 20 % des Schwarms tanzen). Nachgerechnet mit dieser Demo (4000 Läufe je Zelle, Zufalls-Seed 60 000):

| σ, λ | schwach: Arbeit / hier | streng: Arbeit / hier |
|---|---|---|
| 0,2, 0,8 | 100,0 / 99,8 % | 98,4 / 96,5 % |
| 0,2, 0,5 | 90,4 / 94,4 % | 41,6 / 50,9 % |
| 0,2, 0,2 | 70,4 / 74,8 % | 4,4 / 3,7 % |
| 1, 0,8 | 94,8 / 91,7 % | 79,6 / 74,4 % |
| 1, 0,5 | 88,0 / 91,8 % | 37,6 / 46,5 % |
| 1, 0,2 | 76,0 / 79,1 % | 2,8 / 4,9 % |

* **Schwaches Kriterium:** höchstens 4,4 Punkte Abstand. Der Standardfehler der Arbeit liegt je Zelle bei 0 bis 3 Punkten; einzelne Zellen weichen um rund zwei Standardfehler ab (λ 0,5, σ 0,2: +4,0 bei Standardfehler 1,9; λ 0,5, σ 1: +3,8 bei 2,1; λ 0,8, σ 1: −3,1 bei 1,4).
* **Strenges Kriterium bei λ 0,5:** hier 9,3 bzw. 8,9 Punkte **über** der Arbeit, rund drei Standardfehler der Arbeit (3,1 Punkte bei 41,6 % und 250 Läufen). Das ist die offene Frage. **Die Ursache wurde nicht gefunden.**
  Ausprobiert wurde (mit einer anderen Zufallsquelle, 1500 bis 2000 Läufe je Zelle, nicht im Repo): „mindestens doppelt“ statt „mehr als doppelt“, 20 % des besten Ortes statt der Untätigen, Vergleich auch mit den Untätigen,
  Nachahmen nur unter den Tanzenden, Dauer bis „größer null“ statt „größer eins“, Rundung zur nächsten ganzen Zahl, verzögerte Anteile, kein Ruheschritt, Aktualisierung Kundschafterin für Kundschafterin.
  Keine Variante erklärt den Abstand bei λ 0,5; manche verschlechtern die anderen Zellen (diese Proben liegen nicht im Repo und sind nicht durch Tests belegt).
  Die Befunde oben benutzen das schwache Kriterium („strikt vorn“, zum Zeitpunkt der Entscheidung), bei dem der Abstand kleiner ist (höchstens 4,4 Punkte). Ob die ungeklärte Ursache sie berührt, ist offen; besonders die Befunde zu λ 0,5 sind mit diesem Vorbehalt zu lesen.
  Auch bei λ 0,8 liegt das strenge Kriterium unter der Arbeit (−1,9 bzw. −5,2 Punkte, rund zwei Standardfehler der Arbeit).
* **Rundung:** festgelegt durch die Abbruchregel der Arbeit (siehe Modell), nicht offen.

## Ehrliche Grenzen

* Gerechnet wird ein Modell, kein Schwarm; die Quorum-Regel und die Frist gleicher Dauer sind unsere Ergänzung, nicht Teil der Arbeit.
* Zeit ist abstrakt: ein Schritt ist weder Minute noch Stunde. „Schneller“ heißt weniger Schritte.
* Q hängt an n (siehe Befunde); die Zahlen für Q gelten nur für das gerechnete n und die Güten.
* Alle sehen alle Tänze gleich: kein Raum, keine Wege, keine Vorlieben der einzelnen Kundschafterin; fünf Orte, nur zwei Güten-Sätze; μ der Arbeit nicht abgebildet.
* λ = 1 findet nie einen Ort (niemand fängt an) und ist deshalb nicht wählbar; in den Messreihen sind kleine Q kaum besser als Raten, zu hohe werden praktisch nie erreicht (Befunde).
* Die Kernaussage „das Quorum schlägt die Frist“ gilt im gemessenen Raster (λ 0,2 bis 0,9, siehe Befunde), nicht bei wenig oder keinem Nachahmen.
* Die Quorum-Regel ist eine Vereinfachung: echte Schwärme messen nach Seeley und Visscher (2003) ein Quorum am Nistplatz, nicht an den Tänzen.
* Die Frist gleicher Dauer ist ein bestimmter Gegner (Mehrheit nach T Schritten). Andere Gegner (etwa ein Quorum, das mit der Zeit sinkt) wurden nicht gerechnet.
* Die Normalverteilung der Dauer ist die feste 4096-Stufen-Tabelle, nicht die stetige Verteilung.
* Die Prozentzahlen in der App kommen aus 300 bis 2400 Läufen und streuen mit dem Zufalls-Seed (Standardfehler höchstens 0,5/√Läufe; bei 600 Läufen 2,0 Punkte). Die Messreihen sind genauer.
* Der strenge Abstand der Nachrechnung bei λ 0,5 (oben) ist ungeklärt.

## Verifikation

- **Orakel** (`tests/test_oracle_bienen_quorum.py`): eine Schleife über jede einzelne Kundschafterin mit dem skalaren SplitMix64 (`qrm_rng.py`) gegen die gemeinsame Rechnung, **bitgleich** in vier Einstellungen; geschlossene
  stationäre Anteile für λ = 0, σ = 0 (Anteil am Ort j = π_j·q_j/(1 + Σπ_i·q_i)); der erste Tanz einer einzelnen Kundschafterin ist geometrisch; ein Lauf hängt nicht von den anderen Läufen ab.
- **Handrechnung** (`tests/test_algorithm.py`): SplitMix64-Strom und Schlüssel, Quantiltabelle (Symmetrie, Φ, Neuerzeugung mit 60 Stellen), Aufrundung auf jeder Plattform, Wahlgrenzen, Auswertung für alle Q gegen eine einfache Schleife und ein Handbeispiel (Gleichstand zählt als falsch),
  Frist mit genau der mittleren Dauer des Quorums.
- **Randfälle** (`tests/test_edge_cases.py`): n = 1, n am Reglerrand, ungerade n, Q über n und Q gleich n, Q = 1, λ = 0, λ = 1, σ = 0.
- **Verdikte, Presets, Layout, AppTest, Footer, Laufzeit-Importe:** wie in den anderen Demos; `tests/test_claims.py` prüft die Zahlen der Befundtabelle gegen `qrm_tables.json`, rechnet den Fall n = 100 bitgleich neu und prüft die Kriterien der Tabelle 1 an Handwerten.
- **Neu rechnen:** `python tools/qrm_make_tables.py --check` (rund 30 Minuten; mit `--teil faelle`, `--teil fein` oder `--teil tabelle1` einzeln), `python tools/qrm_make_quantiles.py --check`.
- **Umfang:** 110 Tests, seriell unter Windows (8 Minuten auf freiem Rechner, 31 Minuten, wenn nebenher die Messreihen nachgerechnet wurden; die AppTests der Oberfläche und das Neurechnen zweier Messreihen brauchen den größten Teil).
- **Laufzeit** der Rechnung in der App (ein Windows-Rechner, ein Kern, Median von drei Messungen, ohne Grafiken): Voreinstellung (n 200, 600 Läufe) rund 1,5 s; 300 Läufe rund 0,7 s; 2400 Läufe rund 6 s;
  Maximum (n 300, λ 0,95, σ 1, 2400 Läufe) rund 7 s. Nach dem Ändern von Q allein wird nicht neu simuliert (nur die Auswertung, bei 2000 Läufen gemessen rund 0,1 s).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `qrm_algorithm.py` | Kern: Zufallsstrom, Simulation aller Läufe, Quorum für alle Q, Frist gleicher Dauer |
| `qrm_evaluation.py` | Einstellungen, Kennzahlen, Kriterien der Tabelle 1, Verdikte, Messreihen laden |
| `qrm_quantile.py` | feste Tabelle der Normalverteilung (erzeugt) |
| `qrm_tables.json` | feste Messreihen |
| `qrm_constants.py`, `qrm_presets.py`, `qrm_layout.py` | Regler, Presets, Permalink, fester Kopf |
| `qrm_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `qrm_rng.py` | SplitMix64 (Vorlage des Portfolios, nur für die Orakel-Tests) |
| `modul_frisch.py` | lädt geänderte Hilfsmodule nach einem Update neu |
| `tools/qrm_make_tables.py`, `tools/qrm_make_quantiles.py` | Messreihen und Quantiltabelle erzeugen und prüfen |
| `requirements.txt`, `requirements-dev.txt` | Laufzeit-Bibliotheken (ungepinnt), dazu pytest |
| `.github/workflows/tests.yml`, `.gitignore`, `.streamlit/config.toml` | CI, Ignorierliste, Streamlit-Einstellungen |
| `tests/` | Tests |

## Bewusst nicht umgesetzt

Die μ-Mischung der Arbeit (Dauer nach der besten Güte); ein Quorum, das mit der Zeit sinkt; mehr als fünf Orte oder eigene Güten; ein Wechsel der Kundschafterinnen zwischen Orten; PDF-Export.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

## Literatur

* C. List, C. Elsholtz, T. D. Seeley: „Independence and interdependence in collective decision making: an agent-based model of nest-site choice by honeybee swarms“,
  Philosophical Transactions of the Royal Society B 364 (2009), 755–762 (gelesen, als Kopie des PDFs; die Modelleinzelheiten oben stehen dort).
* T. Galla: „Independence and interdependence in the nest-site choice by honeybee swarms: agent-based models, analytical approaches and pattern formation“, arXiv:0909.1582 (gelesen).
* T. D. Seeley, P. K. Visscher: „Choosing a home: how the scouts in a honey bee swarm perceive the completion of their group decision making“, Behavioral Ecology and Sociobiology 54 (2003), 511–520; bei List u. a. als Beleg für die Entscheidung nach einem Quorum zitiert (Zusammenfassung und Diskussion gelesen).
* K. M. Passino, T. D. Seeley: „Modeling and analysis of nest-site selection by honeybee swarms: the speed and accuracy trade-off“, Behavioral Ecology and Sociobiology 59 (2006), 427–442,
  doi 10.1007/s00265-005-0067-y (nur Titel und Angaben bekannt; **nicht gelesen**).

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Koordinationsspiele: von Gleichwahl bis Kaskade](https://sebastianhanisch.net/konzepte-koordinationsspiele.html).
