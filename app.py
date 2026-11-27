"""
app.py
------
Application Gradio : classification de sentiments (positif / négatif / neutre).

Lancement :
    python app.py
puis ouvrir http://127.0.0.1:7860
"""

import gradio as gr

from sentiment import MODEL_NAME, predict

EXAMPLES = [
    ["J'adore ce cours, les explications sont très claires !"],
    ["Le service était lent et la nourriture froide. Très déçu."],
    ["La réunion est prévue demain à 10 heures."],
    ["This movie was absolutely fantastic, I loved every minute."],
    ["الخدمة كانت سيئة جدا ولن أعود مرة أخرى"],
    ["هذا التطبيق رائع وسهل الاستخدام"],
]


def analyze(text: str):
    """Fonction appelée par l'interface : renvoie (verdict, scores)."""
    return predict(text)


def build_interface() -> gr.Blocks:
    with gr.Blocks(title="Analyse de sentiments") as demo:
        gr.Markdown(
            "# 🧠 Analyse de sentiments\n"
            "Saisissez un texte (français, anglais, arabe, ...) : l'application prédit "
            "s'il est **positif**, **négatif** ou **neutre**.\n\n"
            f"Modèle : `{MODEL_NAME}`"
        )

        with gr.Row():
            with gr.Column():
                text_in = gr.Textbox(
                    label="Texte à analyser",
                    placeholder="Écrivez votre texte ici...",
                    lines=5,
                )
                with gr.Row():
                    clear_btn = gr.Button("Effacer")
                    submit_btn = gr.Button("Analyser", variant="primary")

            with gr.Column():
                verdict_out = gr.Textbox(label="Prédiction", interactive=False)
                scores_out = gr.Label(label="Scores par classe", num_top_classes=3)

        gr.Examples(examples=EXAMPLES, inputs=text_in, label="Exemples")

        submit_btn.click(analyze, inputs=text_in, outputs=[verdict_out, scores_out])
        text_in.submit(analyze, inputs=text_in, outputs=[verdict_out, scores_out])
        clear_btn.click(lambda: ("", "", None), outputs=[text_in, verdict_out, scores_out])

    return demo


if __name__ == "__main__":
    build_interface().launch()
