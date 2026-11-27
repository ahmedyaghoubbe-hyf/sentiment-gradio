"""
Tests unitaires (sans télécharger le modèle : on injecte un faux classifieur).

Lancement :
    pytest -q
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from sentiment import normalize_label, predict


def fake_classifier(text, **kwargs):
    # Format renvoyé par transformers avec top_k=None
    return [[
        {"label": "positive", "score": 0.90},
        {"label": "neutral", "score": 0.07},
        {"label": "negative", "score": 0.03},
    ]]


def test_predict_positive():
    verdict, scores = predict("Super !", classifier=fake_classifier)
    assert "Positif" in verdict
    assert set(scores) == {"Positif", "Neutre", "Négatif"}
    assert abs(sum(scores.values()) - 1.0) < 1e-6


def test_empty_text():
    verdict, scores = predict("   ", classifier=fake_classifier)
    assert scores == {}
    assert "saisir" in verdict


@pytest.mark.parametrize(
    "raw, expected",
    [("Negative", "Négatif"), ("NEUTRAL", "Neutre"), ("LABEL_2", "Positif")],
)
def test_normalize_label(raw, expected):
    assert normalize_label(raw) == expected


def test_unknown_label():
    with pytest.raises(ValueError):
        normalize_label("joy")


def test_interface_builds():
    from app import build_interface

    assert build_interface() is not None
