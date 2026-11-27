# 🧠 Analyse de sentiments avec Gradio

Application web qui analyse le sentiment d'un texte et affiche une prédiction :
**positif**, **négatif** ou **neutre**.

> Travail individuel — module *Framework d'Implémentation des Projets IA* (Master IA).

---

## 🎯 Objectif

Transformer un modèle de traitement automatique du langage (NLP) pré-entraîné en une
interface web interactive grâce à **Gradio**, afin que n'importe quel utilisateur puisse
tester la classification de sentiments sans écrire de code.

## 🧩 Modèle utilisé

[`cardiffnlp/twitter-xlm-roberta-base-sentiment`](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment)

- Architecture **XLM-RoBERTa base** (multilingue), affinée sur ~198 M de tweets.
- Fonctionne en **français, anglais, arabe** et d'autres langues.
- 3 classes de sortie : `negative`, `neutral`, `positive`.

## 📁 Structure du projet

```
sentiment-gradio/
├── app.py               # Interface Gradio (point d'entrée)
├── sentiment.py         # Chargement du modèle + fonction predict()
├── evaluate.py          # Petite évaluation sur 12 phrases annotées
├── requirements.txt     # Dépendances
├── tests/
│   └── test_sentiment.py  # Tests unitaires (faux modèle, sans téléchargement)
├── screenshots/         # Captures d'écran de l'application
├── rapport/
│   ├── compte_rendu.tex # Compte rendu (LaTeX)
│   └── compte_rendu.pdf
├── LICENSE
└── README.md
```

## ⚙️ Installation

Prérequis : **Python 3.9+**

```bash
# 1. Cloner le dépôt
git clone https://github.com/<ahmedyaghoubbe-hyf>/sentiment-gradio.git
cd sentiment-gradio

# 2. Créer un environnement virtuel
python -m venv venv
# Windows :
venv\Scripts\activate
# Linux / macOS :
source venv/bin/activate

# 3. Installer les dépendances
pip install -r requirements.txt
```

> Au premier lancement, le modèle (~1,1 Go) est téléchargé automatiquement depuis
> Hugging Face puis mis en cache.

## ▶️ Utilisation

```bash
python app.py
```

Ouvrir ensuite <http://127.0.0.1:7860> dans le navigateur.

1. Saisir un texte (ou cliquer sur un exemple).
2. Cliquer sur **Analyser** (ou appuyer sur Entrée).
3. L'application affiche la classe prédite et la probabilité de chaque classe.

Pour obtenir un lien public temporaire (partage) : remplacer `launch()` par
`launch(share=True)` dans `app.py`.

### Évaluation rapide

```bash
python evaluate.py
```

### Tests

```bash
pytest -q
```

## 🔄 Fonctionnement

```
Texte ──► Tokenizer XLM-R ──► Modèle XLM-RoBERTa ──► softmax (3 classes)
                                                        │
                    Interface Gradio ◄── verdict + scores ┘
```

- `sentiment.py` charge le pipeline `text-classification` **une seule fois**
  (`lru_cache`) et renvoie les scores des 3 classes (`top_k=None`).
- Les étiquettes du modèle sont traduites en français (`Positif`, `Négatif`, `Neutre`).
- `app.py` construit l'interface avec `gr.Blocks` : zone de texte en entrée,
  prédiction + barres de probabilités (`gr.Label`) en sortie.

## 📸 Captures d'écran

| Accueil | Positif |
|---|---|
| ![Accueil](screenshots/01_accueil.png) | ![Positif](screenshots/02_positif.png) |

| Négatif | Neutre |
|---|---|
| ![Négatif](screenshots/03_negatif.png) | ![Neutre](screenshots/04_neutre.png) |

## ⚠️ Limites

- Modèle entraîné sur des **tweets** : moins fiable sur des textes longs ou formels.
- Difficultés avec l'**ironie**, le sarcasme et les négations complexes.
- Textes tronqués à **512 tokens**.
- Arabe dialectal (ex. hassaniya) peu représenté dans les données d'entraînement.
- Le premier lancement nécessite une connexion Internet et ~1 Go d'espace disque.

## 📚 Références

- Barbieri, F., Espinosa Anke, L., & Camacho-Collados, J. (2022).
  *XLM-T: Multilingual Language Models in Twitter for Sentiment Analysis and Beyond.* LREC 2022.
  <https://arxiv.org/abs/2104.12250>
- Fiche du modèle : <https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment>
- Documentation Gradio : <https://www.gradio.app/docs>
- Documentation Transformers (pipelines) : <https://huggingface.co/docs/transformers/main_classes/pipelines>

## 📝 Licence

MIT — voir [LICENSE](LICENSE).
