"""
sentiment.py
------------
Logique métier : chargement du modèle et prédiction du sentiment.

Modèle utilisé : cardiffnlp/twitter-xlm-roberta-base-sentiment
  - Multilingue (français, anglais, arabe, ...).
  - 3 classes : négatif, neutre, positif.
"""

from __future__ import annotations

from functools import lru_cache

MODEL_NAME = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

# Normalisation des étiquettes renvoyées par le modèle -> étiquettes françaises
LABEL_MAP = {
    "negative": "Négatif",
    "neutral": "Neutre",
    "positive": "Positif",
    "label_0": "Négatif",
    "label_1": "Neutre",
    "label_2": "Positif",
}

EMOJI = {"Négatif": "😞", "Neutre": "😐", "Positif": "😊"}


@lru_cache(maxsize=1)
def get_classifier():
    """Charge le pipeline Hugging Face une seule fois (mis en cache)."""
    from transformers import pipeline

    return pipeline(
        task="text-classification",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        top_k=None,  # renvoie les scores des 3 classes
    )


def normalize_label(raw_label: str) -> str:
    """Convertit une étiquette brute du modèle en étiquette française."""
    key = raw_label.strip().lower()
    if key not in LABEL_MAP:
        raise ValueError(f"Étiquette inconnue renvoyée par le modèle : {raw_label!r}")
    return LABEL_MAP[key]


def predict(text: str, classifier=None) -> tuple[str, dict[str, float]]:
    """
    Analyse le sentiment d'un texte.

    Paramètres
    ----------
    text : str
        Texte à analyser.
    classifier : callable, optionnel
        Pipeline à utiliser (permet l'injection d'un faux modèle dans les tests).

    Retour
    ------
    (verdict, scores)
        verdict : texte lisible, ex. "😊 Positif (94.1 %)"
        scores  : dict {"Positif": 0.94, "Neutre": 0.04, "Négatif": 0.02}
    """
    if text is None or not text.strip():
        return "⚠️ Veuillez saisir un texte.", {}

    clf = classifier or get_classifier()
    outputs = clf(text.strip(), truncation=True, max_length=512)

    # Selon la version de transformers, la sortie est [[{...}, ...]] ou [{...}, ...]
    if outputs and isinstance(outputs[0], list):
        outputs = outputs[0]

    scores = {normalize_label(o["label"]): float(o["score"]) for o in outputs}
    best = max(scores, key=scores.get)
    verdict = f"{EMOJI[best]} {best} ({scores[best] * 100:.1f} %)"
    return verdict, scores
