"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben.

Prozentzahlen stehen als 0 … 100 auf den Achsen (Beschriftung „richtig in %“); die Daten kommen als Anteile 0 … 1."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import qrm_constants as C

RATEN = 20.0


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.22), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_kurve(kv, q_gewaehlt: int, n: int, qmax: int | None = None):
    """Oben: Anteil richtiger Entscheidungen über Q; unten: mittlere Zahl der Schritte bis zur Entscheidung. Der gewählte Wert ist markiert."""
    qmax = qmax or C.Q_MAX
    qs = np.arange(C.Q_MIN, qmax + 1)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.55, 0.45])
    fig.add_trace(go.Scatter(x=qs, y=100 * kv.richtig[qs], mode="lines", line=dict(color=C.COLOR_QUORUM, width=3), name="Quorum-Regel",
                             hovertemplate="Q = %{x}: %{y:.1f} % richtig<extra></extra>"), row=1, col=1)
    fig.add_hline(y=RATEN, line=dict(color="gray", dash="dot"), annotation_text="Raten (20 %)", annotation_position="bottom right", row=1, col=1)
    fig.add_trace(go.Scatter(x=[q_gewaehlt], y=[100 * kv.richtig[q_gewaehlt]], mode="markers", marker=dict(size=12, color=C.COLOR_BESTER, line=dict(width=2, color="white")),
                             name="gewähltes Q", hovertemplate="Q = %{x}: %{y:.1f} % richtig<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=qs, y=kv.zeit[qs], mode="lines", line=dict(color=C.COLOR_FRIST, width=3), name="Schritte bis zur Entscheidung", showlegend=True,
                             hovertemplate="Q = %{x}: %{y:.1f} Schritte<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(x=[q_gewaehlt], y=[kv.zeit[q_gewaehlt]], mode="markers", marker=dict(size=12, color=C.COLOR_BESTER, line=dict(width=2, color="white")),
                             showlegend=False, hovertemplate="Q = %{x}: %{y:.1f} Schritte<extra></extra>"), row=2, col=1)
    if n < qmax:
        for r in (1, 2):
            fig.add_vline(x=n, line=dict(color="gray", dash="dash"), row=r, col=1)
        fig.add_annotation(x=n, y=1, yref="paper", text="mehr als alle Kundschafterinnen →", showarrow=False, xanchor="left", font=dict(size=11))
    fig.update_yaxes(title_text="richtig in %", range=[0, 102], row=1, col=1)
    fig.update_yaxes(title_text="Schritte", range=[0, C.HORIZONT], row=2, col=1)
    fig.update_xaxes(title_text="Quorum Q", row=2, col=1)
    return _base(fig, 470)


def build_tempo(tg: dict, q_gewaehlt: int, kv):
    """Die Ebene Tempo gegen Genauigkeit: Quorum-Regel (ein Punkt je Q) und feste Frist (ein Punkt je Frist T)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tg["t"], y=[100 * v for v in tg["t_richtig"]], mode="lines", line=dict(color=C.COLOR_FRIST, width=3), name="feste Frist (nach T Schritten)",
                             hovertemplate="Frist %{x}: %{y:.1f} % richtig<extra></extra>"))
    fig.add_trace(go.Scatter(x=tg["q_zeit"], y=[100 * v for v in tg["q_richtig"]], mode="lines", line=dict(color=C.COLOR_QUORUM, width=3), name="Quorum-Regel (Q laufen lassen)",
                             text=[f"Q = {q}" for q in tg["q"]], hovertemplate="%{text}: %{x:.1f} Schritte, %{y:.1f} % richtig<extra></extra>"))
    fig.add_trace(go.Scatter(x=[kv.zeit[q_gewaehlt]], y=[100 * kv.richtig[q_gewaehlt]], mode="markers", marker=dict(size=12, color=C.COLOR_BESTER, line=dict(width=2, color="white")),
                             name="gewähltes Q", hovertemplate="%{x:.1f} Schritte, %{y:.1f} % richtig<extra></extra>"))
    fig.update_xaxes(title_text="mittlere Zahl der Schritte bis zur Entscheidung", range=[0, C.HORIZONT])
    fig.update_yaxes(title_text="richtig in %", range=[0, 102])
    return _base(fig, 380)


def build_lauf(lauf, nummer: int, q: int, erste: int):
    """Ein einzelner Lauf: Tänzerinnen je Ort über die Zeit. Waagerecht das Quorum, senkrecht der Schritt der Entscheidung."""
    v = lauf.verlauf[:, nummer, :]
    k = v.shape[1]
    fig = go.Figure()
    for j in range(k):
        beste = j == k - 1
        fig.add_trace(go.Scatter(x=list(range(C.HORIZONT)), y=v[:, j].tolist(), mode="lines", line=dict(color=C.COLOR_ORTE[j % len(C.COLOR_ORTE)], width=3 if beste else 1.8),
                                 name=f"Ort {j + 1} (Güte {lauf.gueten[j]:g}){' – der beste' if beste else ''}",
                                 hovertemplate=f"Ort {j + 1}, Schritt %{{x}}: %{{y}} Tänzerinnen<extra></extra>"))
    fig.add_hline(y=q, line=dict(color=C.COLOR_QUORUM, dash="dash"), annotation_text=f"Quorum Q = {q}", annotation_position="top left")
    if erste < C.HORIZONT:
        fig.add_vline(x=erste, line=dict(color="gray", dash="dot"), annotation_text="Schwarm handelt", annotation_position="top right")
    fig.update_xaxes(title_text="Schritt")
    fig.update_yaxes(title_text="tanzende Kundschafterinnen", rangemode="tozero")
    return _base(fig, 380)


def build_messreihe(faelle: list[tuple[str, list[dict]]]):
    """Fest gemessene Fälle: richtig in % über Q, eine Linie je Fall (Name, Zeilen)."""
    farben = ("#B8860B", "#2F6B65", "#4c78a8", "#c97b63", "#7b6bb0", "#888888")
    fig = go.Figure()
    for i, (name, zeilen) in enumerate(faelle):
        fig.add_trace(go.Scatter(x=[z["q"] for z in zeilen], y=[100 * z["richtig"] for z in zeilen], mode="lines+markers", name=name,
                                 line=dict(color=farben[i % len(farben)], width=2.5),
                                 hovertemplate=f"{name}, Q = %{{x}}: %{{y:.1f}} % richtig<extra></extra>"))
    fig.add_hline(y=RATEN, line=dict(color="gray", dash="dot"))
    fig.update_xaxes(title_text="Quorum Q")
    fig.update_yaxes(title_text="richtig in %", range=[0, 102])
    return _base(fig, 380)


def build_abstand(faelle: list[tuple[str, list[dict]]]):
    """Unterschied Quorum minus Frist gleicher Dauer in Prozentpunkten über Q, eine Linie je Fall (Name, Zeilen), mit der Nulllinie."""
    farben = ("#B8860B", "#2F6B65", "#4c78a8", "#c97b63")
    fig = go.Figure()
    for i, (name, zeilen) in enumerate(faelle):
        fig.add_trace(go.Scatter(x=[z["q"] for z in zeilen], y=[100 * z["abstand"] for z in zeilen], mode="lines+markers", name=name,
                                 line=dict(color=farben[i % len(farben)], width=2.5), marker=dict(size=5),
                                 hovertemplate=f"{name}, Q = %{{x}}: %{{y:+.1f}} Punkte<extra></extra>"))
    fig.add_hline(y=0, line=dict(color="gray", dash="dot"))
    fig.update_xaxes(title_text="Quorum Q")
    fig.update_yaxes(title_text="Quorum minus Frist (Punkte)")
    return _base(fig, 380)
