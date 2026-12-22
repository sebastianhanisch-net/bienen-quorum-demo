"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, Permalink-Grenzen."""

import qrm_constants as C
import qrm_evaluation as ev
import qrm_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_slider_bounds():
    for name, p in C.PRESETS.items():
        assert C.N_MIN <= p["n"] <= C.N_MAX and C.Q_MIN <= p["q"] <= C.Q_MAX, name
        assert C.LAM_MIN <= p["lam"] <= C.LAM_MAX and C.SIGMA_MIN <= p["sigma"] <= C.SIGMA_MAX, name
        assert p["gueten"] in C.GUETEN and p["laeufe"] in C.LAEUFE_WAHL and 0 <= p["seed"] <= C.SEED_MAX, name


def test_default_preset_equals_the_default_settings():
    assert ev.Settings(**C.PRESETS[C.PRESET_STANDARD]) == ev.Settings()
    assert next(iter(C.PRESETS)) == C.PRESET_STANDARD


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_lambda_eins_ist_nicht_waehlbar():
    """Bei λ = 1 fände nie jemand einen ersten Ort (README, Messung in den Tests der Randfälle); der Regler endet davor."""
    assert C.LAM_MAX < 1.0


def test_die_laeufe_der_voreinstellung_stehen_in_der_auswahl():
    assert C.DEFAULT_LAEUFE in C.LAEUFE_WAHL
