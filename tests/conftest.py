"""Gemeinsame Fixtures: eine kleine, feste Simulation, an der die Auswertung geprüft wird."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import qrm_algorithm as A  # noqa: E402
import qrm_constants as C  # noqa: E402


@pytest.fixture(scope="session")
def lauf_klein():
    """60 Läufe mit n = 40 und den Güten der Arbeit (schnell, reicht für Invarianten und Gegenproben)."""
    return A.simuliere(0.8, 0.2, C.GUETEN["schwer"], 40, 60, 3)
