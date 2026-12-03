import numpy as np
import pytest

from app.predictor import (
    CLASSES,
    FEATURES,
    clean_code,
    clean_text,
    normalize_features,
    predict_one,
)


class FakeModel:
    classes_ = np.array(CLASSES, dtype=object)

    def predict_proba(self, frame):
        assert list(frame.columns) == FEATURES
        return np.array([[0.15, 0.70, 0.15]])


def test_clean_text_removes_accents_and_collapses_spaces():
    assert clean_text("  Estado   de México ") == "ESTADO DE MEXICO"


def test_clean_code_pads_and_checks_width():
    assert clean_code("1234", 6) == "001234"
    assert clean_code("812", 5, optional=True) == "00812"
    assert clean_code(None, 5, optional=True) == "__MISSING__"
    with pytest.raises(ValueError):
        clean_code("1234567", 6)


def test_normalize_features_matches_training_schema():
    frame = normalize_features("Sinaloa", "Ahome", "461110", "81200", "Abarrotes")
    assert list(frame.columns) == FEATURES
    assert frame.iloc[0].to_dict() == {
        "estado": "SINALOA",
        "municipio": "AHOME",
        "scian": "461110",
        "cp": "81200",
        "giro": "ABARROTES",
    }


def test_state_alias_and_optional_inputs():
    frame = normalize_features("Estado de México", "Texcoco", "339999")
    assert frame.iloc[0]["estado"] == "MEXICO"
    assert frame.iloc[0]["cp"] == "__MISSING__"
    assert frame.iloc[0]["giro"] == "__MISSING__"


def test_predict_one_maps_probability_to_expected_label():
    bundle = {
        "model": FakeModel(),
        "classes": CLASSES,
        "features": FEATURES,
        "source_version": "SIEM_2025_10",
        "model_version": "test",
    }
    frame = normalize_features("Sinaloa", "Ahome", "461110")
    result = predict_one(bundle, frame)
    assert result["prediction"] == "11 a 50"
    assert result["probabilities"]["11 a 50"] == pytest.approx(0.70)


def test_packaged_production_artifact_loads_and_predicts():
    from app.predictor import MODEL_PATH, load_model

    if not MODEL_PATH.is_file():
        pytest.skip("El artefacto de producción aún no se ha generado.")
    bundle = load_model()
    frame = normalize_features("Sinaloa", "Ahome", "461110", "81200", "Abarrotes")
    result = predict_one(bundle, frame)
    assert result["prediction"] in CLASSES
    assert set(result["probabilities"]) == set(CLASSES)
    assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)


def test_predict_one_flags_close_top_categories_as_uncertain():
    class CloseModel:
        classes_ = np.array(CLASSES, dtype=object)

        def predict_proba(self, frame):
            return np.array([[0.326, 0.332, 0.342]])

    bundle = {
        "model": CloseModel(),
        "classes": CLASSES,
        "features": FEATURES,
        "source_version": "SIEM_2025_10",
        "model_version": "test",
    }
    frame = normalize_features("Nuevo León", "Monterrey", "332710", "64000", "Maquinado")
    result = predict_one(bundle, frame)

    assert result["prediction"] == "51 o más"
    assert result["top_alternative"] == "11 a 50"
    assert result["margin_percentage_points"] == pytest.approx(1.0)
    assert result["is_uncertain"] is True


def test_predict_one_does_not_flag_a_clearer_margin():
    class SeparatedModel:
        classes_ = np.array(CLASSES, dtype=object)

        def predict_proba(self, frame):
            return np.array([[0.70, 0.20, 0.10]])

    bundle = {
        "model": SeparatedModel(),
        "classes": CLASSES,
        "features": FEATURES,
        "source_version": "SIEM_2025_10",
        "model_version": "test",
    }
    frame = normalize_features("Sinaloa", "Ahome", "461110")
    result = predict_one(bundle, frame)

    assert result["prediction"] == "0 a 10"
    assert result["margin_percentage_points"] == pytest.approx(50.0)
    assert result["is_uncertain"] is False


def test_predict_one_rejects_invalid_model_probabilities():
    class InvalidModel:
        classes_ = np.array(CLASSES, dtype=object)

        def predict_proba(self, frame):
            return np.array([[np.nan, 0.5, 0.5]])

    bundle = {
        "model": InvalidModel(),
        "classes": CLASSES,
        "features": FEATURES,
        "source_version": "SIEM_2025_10",
        "model_version": "test",
    }
    frame = normalize_features("Sinaloa", "Ahome", "461110")

    with pytest.raises(ValueError, match="probabilidades no válidas"):
        predict_one(bundle, frame)
