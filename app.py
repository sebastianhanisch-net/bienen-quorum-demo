"""Quorum der Bienen – wann entscheidet der Schwarm? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ein Bienenschwarm sucht eine neue Wohnung. Er handelt, sobald Q Kundschafterinnen für denselben Ort tanzen. Wie schnell und wie richtig
ist diese Entscheidung, und was ändert ein anderes Q? Modell nach List, Elsholtz, Seeley (2009); die Quorum-Regel ist unsere Ergänzung.

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import streamlit as st

import qrm_algorithm as A
import qrm_constants as C
import qrm_evaluation as ev
from qrm_layout import dunkles_design, kopf_css
from qrm_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from qrm_visualization import build_abstand, build_kurve, build_lauf, build_messreihe, build_tempo

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Quorum der Bienen – Sebastian Hanisch", layout="wide")


@st.cache_resource(show_spinner="Der Schwarm sucht eine Wohnung …", max_entries=4)
def _simulation(n, lam, sigma, gueten, laeufe, seed):
    return ev.simulation(n, lam, sigma, gueten, laeufe, seed)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in qrm_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🐝 Quorum der Bienen – wann entscheidet der Schwarm?")
st.markdown(
    """
Ein Bienenschwarm hängt als Traube an einem Ast und sucht eine neue Wohnung. **Kundschafterinnen** finden Orte und tanzen für sie, je besser der Ort,
desto länger. Wer noch nichts weiß, folgt oft den Tänzen der anderen. Wann ist die Entscheidung gefallen? Wir rechnen mit einer einfachen Regel, einer **Vereinfachung**: **sobald Q Kundschafterinnen
für denselben Ort tanzen, gilt die Entscheidung als gefallen.** (Echte Bienen scheinen nach Seeley und Visscher (2003) ein Quorum am Nistplatz zu spüren, nicht an den Tänzen; mehr unten.) Diese Demo fragt: **Wie schnell und wie richtig entscheidet der Schwarm bei einem bestimmten Q,
und lohnt das mehr als eine feste Frist mit derselben mittleren Dauer?**

Wer zuerst ohne Fachwörter lesen will, öffnet **💬 In einfachen Worten**. Weiter unten: **Messreihen über viele Läufe** (🔬), **🚧 Wo die Annahmen enden** und **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/bienen-quorum-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Bienenschwarm sucht eine neue Wohnung. Kundschafterinnen finden Orte und tanzen für sie, je besser der Ort, desto länger. Wer noch nichts weiß, folgt oft den Tänzen. Die Demo nimmt an: Sobald genug Kundschafterinnen **für denselben Ort** tanzen, ist entschieden. Diese Mindestzahl heißt Quorum.

Ein kleines Quorum ist schnell, aber oft falsch, ein großes meist genauer und langsamer. Meist ist das Quorum besser als eine feste Frist mit derselben Dauer, aber nicht immer. Es ist ein Modell, und das Zählen der Tänze ist eine Vereinfachung.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/bienen-quorum-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert das Modell", expanded=True):
    st.markdown(
        f"""
1. Es gibt {len(C.GUETEN[C.DEFAULT_GUETEN])} mögliche Orte mit einer **Güte** (je höher, desto besser; der beste ist der letzte). Zu Beginn tanzt niemand.
2. In jedem Schritt wählt jede Kundschafterin, die gerade nicht tanzt, einen Ort: mit dem Gewicht **λ** den Tänzen der anderen folgend
   (je mehr tanzen, desto wahrscheinlicher), mit dem Gewicht 1 − λ auf eigene Faust (jeder Ort mit {C.PI_ORT * 100:.0f} %, sonst keinen Ort).
3. Wer einen Ort wählt, tanzt für ihn so lange wie seine Güte, **verfälscht durch die Ungenauigkeit σ** (je größer σ, desto stärker streut die Dauer).
4. **Quorum-Regel (unsere Ergänzung und Vereinfachung):** Sobald Q Kundschafterinnen für denselben Ort tanzen, handelt der Schwarm. Gelingt das in {C.HORIZONT - 1} Schritten nicht,
   entscheidet der Ort mit den meisten Tänzerinnen. **Richtig** heißt: der beste Ort hat dann mehr Tänzerinnen als jeder andere.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    q = st.slider("Quorum Q", *bounds("q_slider"), key="q_slider", step=1,
                  help="So viele Kundschafterinnen müssen für denselben Ort tanzen, bevor der Schwarm handelt. Der Hauptregler.")
    lam = st.slider("Nachahmen λ", *bounds("lam_slider"), key="lam_slider", step=0.05,
                    help="Wie stark die Tänze der anderen die Ortswahl bestimmen. 0: jede sucht allein. Bei 1 fände nie jemand einen ersten Ort, deshalb höchstens 0,95.")
    sigma = st.slider("Ungenauigkeit σ", *bounds("sigma_slider"), key="sigma_slider", step=0.1,
                      help="Wie ungenau die Güte eines Ortes in die Tanzdauer eingeht. 0: genau; 1: sehr ungenau.")
    n = st.slider("Kundschafterinnen n", *bounds("n_slider"), key="n_slider", step=10,
                  help="Größe des Schwarms. Das sinnvolle Q hängt an n: bei der Hälfte der Kundschafterinnen reicht ein kleineres Q.")
    gueten = st.radio("Güten der Orte", list(C.GUETEN), key="gueten_radio", format_func=lambda g: C.GUETEN_NAMEN[g],
                      help="„schwer“: der beste Ort (10) ist nur wenig besser als der zweitbeste (9), wie in der Arbeit. „klar“: 10 gegen 6.")
    st.markdown("**Wiederholungen**")
    laeufe = st.select_slider("Läufe", options=list(C.LAEUFE_WAHL), key="laeufe_slider",
                              help="Wie viele Schwärme gerechnet werden. Mehr Läufe: genauere Prozentzahlen, längere Rechenzeit.")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neue Läufe würfeln", width="stretch", on_click=randomize_seed)

sync_query_params({"q_slider": int(q), "lam_slider": round(float(lam), 2), "sigma_slider": round(float(sigma), 2), "n_slider": int(n),
                   "gueten_radio": str(gueten), "laeufe_slider": int(laeufe), "seed_input": int(seed)})

settings = ev.Settings(int(n), int(q), float(lam), float(sigma), str(gueten), int(laeufe), int(seed))
lauf, kv = _simulation(*ev.simulation_schluessel(settings))
k = ev.kennzahlen(kv, settings.q, settings.n)

# --- Das gewählte Q ------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Wie gut entscheidet der Schwarm bei diesem Q?")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Bester Ort gewählt", ev.prozent(k["richtig"]), delta=f"{ev.punkte(k['abstand'])} gegen Frist", delta_color="normal",
          help="Anteil der Läufe, in denen der beste Ort im Moment der Entscheidung strikt die meisten Tänzerinnen hat. Ein Gleichstand zählt als falsch. Das Delta vergleicht mit einer festen Frist gleicher mittlerer Dauer.")
m2.metric("Schritte bis zur Entscheidung", ev.komma(k["zeit"], 1), help=f"Mittelwert über alle Läufe; ohne Quorum zählt der letzte Schritt ({C.HORIZONT - 1}). Eine abstrakte Zeiteinheit, keine Minuten.")
m3.metric("Läufe ohne Quorum", ev.prozent(k["ohne"]), help="In diesen Läufen tanzen nie Q Kundschafterinnen für denselben Ort. Dann entscheidet die Mehrheit nach dem letzten Schritt.")
m4.metric("Feste Frist, gleiche Dauer", ev.prozent(k["frist"]), help="Der Schwarm wartet eine feste Zahl von Schritten (zwei benachbarte Fristen gemischt), im Mittel genau so lange wie die Quorum-Regel, und nimmt dann die Mehrheit.")
st.caption(f"Gerechnet mit {settings.laeufe} Läufen: der Standardfehler jeder Prozentzahl ist höchstens {ev.komma(100 * 0.5 / settings.laeufe ** 0.5, 1)} Punkte; "
           f"der Unterschied zur Frist wird an denselben Läufen gemessen (hier Standardfehler ±{ev.komma(100 * k['se'], 1)} Punkte). "
           f"Die feste Frist mischt die Fristen {k['frist_unten']} und {k['frist_oben']}, damit die mittlere Dauer genau stimmt.")
art, text = ev.verdict_quorum(k)
getattr(st, art)(text)

st.markdown("---")

# --- Q durchfahren -------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Was ändert ein anderes Q?")
qmax_bild = min(C.Q_MAX, max(settings.n + 20, settings.q + 10))
st.plotly_chart(build_kurve(kv, settings.q, settings.n, qmax_bild), width="stretch", key="kurve_chart")
st.caption("Oben: wie oft der beste Ort gewählt wird. Unten: wie viele Schritte es im Mittel dauert. Beides aus denselben Läufen, für jedes Q einzeln ausgewertet. "
           "Wo das Quorum nie erreicht wird (Q über der Zahl der Kundschafterinnen), entscheidet immer die Mehrheit nach dem letzten Schritt.")
unten, oben = max(C.Q_MIN, settings.q - 30), min(settings.n, settings.q + 30)
zeilen = [{"q": qq, "richtig": float(kv.richtig[qq]), "zeit": float(kv.zeit[qq])} for qq in sorted({unten, settings.q, oben}) if qq <= settings.n]
st.info(ev.verdict_kurve(zeilen))

st.markdown("---")

st.markdown("## 🎯 Quorum gegen feste Frist")
qs_tempo = range(C.Q_MIN, min(settings.n, C.Q_MAX) + 1)
tg = ev.tempo_genauigkeit(kv, qs_tempo)
st.plotly_chart(build_tempo(tg, settings.q, kv), width="stretch", key="tempo_chart")
st.caption("Jeder Punkt der gelben Kurve ist ein Q; jeder Punkt der blauen eine feste Frist (der Schwarm wartet T Schritte und nimmt dann die Mehrheit). "
           "Wer bei gleicher Dauer höher liegt, entscheidet besser. Die Frist kennt den Stand der Tänze nicht; das Quorum schaut hin.")

st.markdown("---")

# --- Ein Lauf ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ein einzelner Schwarm")
if not 1 <= st.session_state.get("lauf_nr", 1) <= settings.laeufe:
    st.session_state["lauf_nr"] = 1                                       # weniger Läufe gewählt als die gemerkte Nummer
nummer = st.number_input("Lauf Nr.", 1, settings.laeufe, step=1, key="lauf_nr", help="Jeder Lauf ist ein Schwarm mit anderem Zufall (Zufalls-Seed oben).") - 1
erste = int(kv.erste[settings.q][nummer])
st.plotly_chart(build_lauf(lauf, int(nummer), settings.q, erste), width="stretch", key="lauf_chart")
if erste < C.HORIZONT:
    ort = int(lauf.verlauf[erste, nummer].argmax()) + 1
    st.caption(f"Im Schritt {erste} tanzen erstmals {settings.q} Kundschafterinnen für denselben Ort: der Schwarm handelt und wählt Ort {ort} "
               f"({'den besten' if ort == len(lauf.gueten) else 'nicht den besten'}).")
else:
    st.caption(f"In diesem Lauf tanzen nie {settings.q} Kundschafterinnen für denselben Ort. Nach {C.HORIZONT - 1} Schritten entscheidet die Mehrheit.")

st.markdown("---")

# --- Messreihen ----------------------------------------------------------------------------------------------------------------------------

t = ev.tabellen()
einst = t["einstellung"]
laeufe_text = f"{einst['laeufe']:,}".replace(",", ".")          # nur die Zahl bekommt den Tausenderpunkt, nicht der ganze Satz
st.caption(f"Die folgenden Messreihen sind fest gerechnet ({laeufe_text} Läufe je Fall, hängen nicht an den Reglern).")


def _tabelle(zeilen):
    return [{"Q": z["q"], "richtig": ev.prozent(z["richtig"], 1), "Schritte": ev.komma(z["zeit"], 1), "ohne Quorum": ev.prozent(z["ohne"], 1),
             "Frist gleicher Dauer": ev.prozent(z["frist"], 1), "Unterschied": ev.punkte(z["abstand"])} for z in zeilen]


st.subheader("🔬 Die Voreinstellung über Q")
z0 = ev.tabellen_zeilen(t, C.DEFAULT_LAM, C.DEFAULT_SIGMA)
st.dataframe(_tabelle(z0), width="stretch", hide_index=True, key="voreinstellung_tabelle")
s20, s60, s100, s140 = (ev.zeile_zu_q(z0, qq) for qq in (20, 60, 100, 140))
st.info(f"Bei λ = {ev.komma(C.DEFAULT_LAM, 1)} und σ = {ev.komma(C.DEFAULT_SIGMA, 1)} (Güten wie in der Arbeit): Q = 20 gibt {ev.prozent(s20['richtig'])} richtig nach {ev.komma(s20['zeit'], 1)} Schritten, "
        f"das ist nahe am Raten ({ev.prozent(ev.RATEN)}). Q = 60 gibt {ev.prozent(s60['richtig'])} nach {ev.komma(s60['zeit'], 1)}, Q = 100 gibt {ev.prozent(s100['richtig'])} nach {ev.komma(s100['zeit'], 1)}, "
        f"Q = 140 gibt {ev.prozent(s140['richtig'])} nach {ev.komma(s140['zeit'], 1)}. Hier macht ein höheres Q den Schwarm genauer und langsamer; bei wenig Nachahmen gilt das nicht durchgehend (unten).")

st.markdown("---")

st.subheader("🔬 Nachahmen verschiebt die Kurve")
linien = [(f"λ = {ev.komma(l, 1)}", ev.tabellen_zeilen(t, l, C.DEFAULT_SIGMA)) for l in (0.2, 0.5, 0.8, 0.9)]
st.plotly_chart(build_messreihe(linien), width="stretch", key="lambda_chart")
r5, r8, r9 = (ev.zeile_zu_q(ev.tabellen_zeilen(t, l, C.DEFAULT_SIGMA), 100) for l in (0.5, 0.8, 0.9))
st.info(f"Bei gleichem Q = 100 ist der Schwarm mit λ = 0,5 in {ev.prozent(r5['richtig'])} richtig nach {ev.komma(r5['zeit'], 1)} Schritten, mit λ = 0,8 in {ev.prozent(r8['richtig'])} nach "
        f"{ev.komma(r8['zeit'], 1)} und mit λ = 0,9 in {ev.prozent(r9['richtig'])} nach {ev.komma(r9['zeit'], 1)}. Von λ = 0,5 über 0,8 bis 0,9 wird der Schwarm bei gleichem Q schneller und ungenauer, "
        "vermutlich weil sich die Tänze verstärken, bevor die guten Orte sich durchgesetzt haben (nicht geprüft). Bei λ = 0,2 wird Q = 100 nie erreicht: dann entscheidet die Mehrheit nach 299 Schritten (75,0 % richtig).")

st.markdown("---")

st.subheader("🔬 Wann schlägt das Quorum die feste Frist?")
zaehl = ev.qs_mit_vorteil(t)
vt = ev.verteilung_vorteil(t)
st.info(f"Von {sum(len(v) for v in t['faelle'].values())} gemessenen Kombinationen aus Fall und Q zählen {zaehl['besser'] + zaehl['gleich'] + zaehl['schlechter']} (ohne die, in denen das Quorum in mindestens der Hälfte der Läufe nie erreicht wird): "
        f"Das Quorum ist in {zaehl['besser']} erkennbar besser als die Frist gleicher Dauer (Unterschied über zwei Standardfehler), in {zaehl['gleich']} nicht erkennbar verschieden und in {zaehl['schlechter']} erkennbar schlechter. "
        f"Das gilt für das gemessene Raster (λ von 0,2 bis 0,9). Oft ist der Vorsprung klein: bei {vt['unter1']} der {vt['anzahl']} Fälle mit erkennbarem Vorsprung unter 1 Punkt, bei {vt['unter5']} unter 5 Punkten, im Median {ev.komma(vt['median'], 1)} Punkte. "
        "Bei wenig oder keinem Nachahmen ist das Bild anders (unten).")
zeilen_alle = []
for schluessel, zeilen in t["faelle"].items():
    gt, nn, ll, ss = schluessel.split("/")
    for z in zeilen:
        zeilen_alle.append({"Güten": gt, "n": int(nn), "λ": ev.komma(float(ll), 1), "σ": ev.komma(float(ss), 1), "Q": z["q"], "richtig": ev.prozent(z["richtig"], 1),
                            "Schritte": ev.komma(z["zeit"], 1), "ohne Quorum": ev.prozent(z["ohne"], 1), "Frist gleicher Dauer": ev.prozent(z["frist"], 1),
                            "Unterschied": ev.punkte(z["abstand"]), "Standardfehler": ev.komma(100 * z["se"], 1)})
with st.expander("Alle gemessenen Fälle"):
    st.dataframe(zeilen_alle, width="stretch", hide_index=True, key="alle_tabelle")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Wo die feste Frist besser ist: wenig oder kein Nachahmen")
fein_linien = [("λ = 0, σ = 0,2", ev.fein_zeilen(t, 0.0, 0.2)), ("λ = 0, σ = 0", ev.fein_zeilen(t, 0.0, 0.0)), ("λ = 0,1, σ = 0,2", ev.fein_zeilen(t, 0.1, 0.2))]
st.plotly_chart(build_abstand(fein_linien), width="stretch", key="fein_chart")
f1, f2, f3 = (ev.schlechteste_stelle(z) for _, z in fein_linien)
st.info(f"Die Aussage „das Quorum schlägt die Frist“ gilt im gemessenen Raster mit λ von 0,2 bis 0,9, nicht bei wenig oder keinem Nachahmen. Dort gibt es Werte von Q, bei denen die feste Frist erkennbar besser ist: "
        f"bei λ = 0, σ = 0,2 am meisten bei Q = {f1['q']} ({ev.punkte(f1['abstand'])}, Standardfehler {ev.komma(100 * f1['se'], 1)}), bei λ = 0, σ = 0 bei Q = {f2['q']} ({ev.punkte(f2['abstand'])}, {ev.prozent(f2['richtig'])} gegen {ev.prozent(f2['frist'])}), "
        f"bei λ = 0,1, σ = 0,2 bei Q = {f3['q']} ({ev.punkte(f3['abstand'])}). Ein paar Q weiter liegt das Quorum dagegen weit vorn (λ = 0, σ = 0,2, Q = 50: {ev.punkte(ev.zeile_zu_q(fein_linien[0][1], 50)['abstand'])}). Warum, wurde nicht untersucht.")
st.markdown("---")

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was das bedeutet |
|---|---|
| **„Das Quorum schlägt die Frist“ hat einen Gültigkeitsbereich** | Gemessen für λ von 0,2 bis 0,9 (n 200 und 100, zwei Güten-Sätze, σ 0,2 und 1). Bei wenig oder keinem Nachahmen ist die Frist bei manchen Q deutlich besser (Messreihe oben); für andere Einstellungen ist es nicht gemessen. |
| **Das Modell ist nicht der Schwarm** | Gerechnet wird das Modell von List, Elsholtz, Seeley (2009). Über echte Bienen sagt die Demo nichts. |
| **Die Quorum-Regel ist unsere Ergänzung und eine Vereinfachung** | Die Arbeit erwähnt das Quorum und bildet es durch zwei Kriterien am letzten Zeitpunkt ab. Die Stoppregel „sobald Q tanzen“ und der Vergleich mit der festen Frist stammen von uns. Nach Seeley und Visscher (2003) wird das echte Quorum am Nistplatz gemessen (10 bis 15 oder mehr Kundschafterinnen dort), nicht an den Tänzen; die Zahlen für Q hier sind mit diesen nicht vergleichbar. |
| **Das strenge Kriterium der Arbeit treffen wir bei λ = 0,5 nicht** | Unsere Nachrechnung der Tabelle 1 liegt dort rund 9 Punkte über der Arbeit, die Ursache ist ungeklärt (README). Befunde zu λ = 0,5 sind mit diesem Vorbehalt zu lesen. |
| **Abstrakte Zeit** | Ein Schritt ist keine Minute und keine Stunde. „Schnell“ heißt nur: weniger Schritte. |
| **Q hängt an der Schwarmgröße** | Q ist eine Anzahl, kein Anteil. Bei kleinerem n wird dasselbe Q meist schwerer erreicht; Q = n verlangt, dass alle zugleich für denselben Ort tanzen, Q über n wird nie erreicht. Zahlen für Q gelten nur für das gerechnete n. |
| **Der Raum ist ein Schwarm** | Alle sehen alle Tänze gleich gut; keine Orte im Raum, keine Wege, keine Vorlieben der einzelnen Biene. |
| **Fünf Orte, feste Güten** | Andere Zahlen und Verteilungen der Güten können das Bild verschieben; die Voreinstellung ist die schwere Wahl der Arbeit. |
| **Kleines Q ist (in den Messreihen) kaum besser als Raten** | In den Messreihen (Q = 20 und 30 bei n = 200) entscheidet der Schwarm fast so, als würde er raten. Wie klein „klein“ ist, hängt von n, λ und den Güten ab: bei λ = 0 gibt schon Q = 43 rund 57 % (Messreihe unten). |
| **λ = 1 findet nichts** | Wenn alle nur den Tänzen folgen und anfangs niemand tanzt, fängt nie jemand an. Deshalb höchstens λ = 0,95. |
| **Die Wiederholungen sind Stichproben** | Die Prozentzahlen oben schwanken mit der Zahl der Läufe und dem Zufalls-Seed. Die Messreihen unten sind fest und haben einen kleineren Standardfehler. |
| **Zufall nur über SplitMix64** | Die Normalverteilung der Dauer kommt aus einer festen Tabelle mit 4096 Werten, nicht aus einer Bibliotheksfunktion: gleiche Zahlen auf jedem Rechner. Das ist eine kleine Näherung der Normalverteilung. |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/bienen-quorum-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $n$ Kundschafterinnen und $k$ Orte mit Güten $q_1,\dots,q_k$; gesucht ist, wann $Q$ Tänzerinnen für denselben Ort tanzen und ob das der beste Ort ist.

| Symbol | Bedeutung |
|---|---|
| $n$, $k$ | Zahl der Kundschafterinnen und der Orte |
| $q_j$ | Güte von Ort $j$ (Ort $k$ ist der beste) |
| $\pi_j$ | Wahrscheinlichkeit, ohne fremde Tänze Ort $j$ zu finden: $\pi_j = 0{,}05$, $\pi_0 = 1-0{,}05\,k$ (kein Ort) |
| $f_j(t)$ | Anteil aller $n$ Kundschafterinnen, die zur Zeit $t$ für Ort $j$ tanzen ($j=0$: keinen Ort) |
| $\lambda$ | Gewicht des Nachahmens |
| $\sigma$ | Ungenauigkeit der Dauer |
| $Q$ | Quorum |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/bienen-quorum-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Wahl.** Wer zur Zeit $t$ nicht tanzt (und frei ist), wählt zur Zeit $t+1$ den Ort $j$ mit der Wahrscheinlichkeit
$p_j = (1-\lambda)\,\pi_j + \lambda\, f_j(t)$ (wählt $j = 0$, passiert nichts).

**Dauer.** Wer Ort $j$ wählt, tanzt $D = \lceil q_j\, e^{\sigma z}\,\rceil$ Schritte mit $z\sim\mathcal N(0,1)$ (mindestens 1, höchstens 300), und ruht danach einen Schritt.

**Quorum-Regel.** $\tau(Q) = \min\{t:\ \max_j N_j(t) \ge Q\}$, wobei $N_j(t)$ die Zahl der Tänzerinnen für Ort $j$ ist; ohne ein solches $t$ gilt $\tau = 299$.
Die Entscheidung ist **richtig**, wenn $N_k(\tau) > N_j(\tau)$ für alle $j<k$.

**Feste Frist gleicher Dauer.** Entscheide zur Zeit $T$ nach der Mehrheit; $T$ ist $\lfloor\bar\tau\rfloor$ mit Wahrscheinlichkeit $1-a$ und $\lfloor\bar\tau\rfloor+1$ mit Wahrscheinlichkeit $a$, wobei $a=\bar\tau-\lfloor\bar\tau\rfloor$. So ist die mittlere Dauer genau $\bar\tau$, die der Quorum-Regel.

**Literatur.** C. List, C. Elsholtz, T. D. Seeley, „Independence and interdependence in collective decision making: an agent-based model of nest-site choice by honeybee swarms“,
Phil. Trans. R. Soc. B 364 (2009), 755–762 (gelesen). Zum Modell außerdem T. Galla, „Independence and interdependence in the nest-site choice by honeybee swarms: agent-based models, analytical approaches and pattern formation“, arXiv:0909.1582 (gelesen).
Seeley und Visscher (2003, Behav. Ecol. Sociobiol. 54, 511–520; Zusammenfassung und Diskussion gelesen) fanden: Einigkeit unter den Tänzerinnen war für den Aufbruch weder nötig noch ausreichend; ein Anwachsen auf 10 bis 15 oder mehr Kundschafterinnen **an einem Nistkasten** ging dem Beginn der Flugvorbereitung regelmäßig voraus (das Quorum „kann zutreffen“, so ihre Formulierung), und sie vermuten, dass die Quorumhöhe zwischen Genauigkeit (großes Quorum) und Tempo (kleines Quorum) abwägt. **Unsere Regel zählt stattdessen Tänzerinnen und ist eine Vereinfachung,** weil das Modell keine Besuche am Nistplatz kennt. Dass die Höhe des Quorums zwischen Tempo und Genauigkeit abwägt, ist nach ihrem Titel auch das Thema von K. M. Passino, T. D. Seeley (2006, Behav. Ecol. Sociobiol. 59, 427–442); diese Arbeit wurde nicht gelesen. Neu an dieser Demo ist nur die Nachrechnung im Modell von List u. a. mit dem Vergleich gegen eine Frist gleicher Dauer.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Koordinationsspiele: von Gleichwahl bis Kaskade](https://sebastianhanisch.net/konzepte-koordinationsspiele.html)."
)
