"""
evaluate.py
-----------
Petite évaluation du modèle sur un jeu de phrases annotées à la main.
Sert à remplir la section « Résultats » du compte rendu.

Lancement :
    python evaluate.py
"""

from sentiment import predict

# (texte, étiquette attendue)
SAMPLES = [
    ("J'adore ce cours, les explications sont très claires !", "Positif"),
    ("Excellent travail, je suis très satisfait du résultat.", "Positif"),
    ("This movie was absolutely fantastic, I loved every minute.", "Positif"),
    ("هذا التطبيق رائع وسهل الاستخدام", "Positif"),
    ("Le service était lent et la nourriture froide. Très déçu.", "Négatif"),
    ("Ce produit est une arnaque, il s'est cassé au bout de deux jours.", "Négatif"),
    ("The worst customer support I have ever experienced.", "Négatif"),
    ("الخدمة كانت سيئة جدا ولن أعود مرة أخرى", "Négatif"),
    ("La réunion est prévue demain à 10 heures.", "Neutre"),
    ("Le colis contient trois livres et un cahier.", "Neutre"),
    ("The train leaves from platform 4.", "Neutre"),
    ("تبدأ المحاضرة في الساعة الثامنة صباحا", "Neutre"),
]


def main():
    correct = 0
    print(f"{'Attendu':<9} {'Prédit':<9} {'Confiance':>9}  Texte")
    print("-" * 80)
    for text, expected in SAMPLES:
        _, scores = predict(text)
        pred = max(scores, key=scores.get)
        ok = pred == expected
        correct += ok
        mark = "✓" if ok else "✗"
        print(f"{expected:<9} {pred:<9} {scores[pred]*100:8.1f}% {mark} {text[:45]}")
    print("-" * 80)
    print(f"Exactitude : {correct}/{len(SAMPLES)} = {correct/len(SAMPLES)*100:.1f} %")


if __name__ == "__main__":
    main()
