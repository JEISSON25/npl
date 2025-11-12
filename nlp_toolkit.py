# nlp_toolkit.py
"""
Toolkit sencillo para:
 - Zero-shot topic/intent classification (multilingüe)
 - Sentiment analysis (multilingüe)
 - Pequeñas utilidades: detección de idioma

Uso:
    from nlp_toolkit import zero_shot_classify, sentiment_analysis, detect_language
"""

from transformers import pipeline
from langdetect import detect, DetectorFactory
import os

DetectorFactory.seed = 0  # reproducibilidad para langdetect

# Crea pipelines de manera lazy (solo si se usan)
_PIPELINES = {}

def get_pipeline(name):
    """
    name: 'zero-shot', 'sentiment'
    """
    if name in _PIPELINES:
        return _PIPELINES[name]

    if name == "zero-shot":
        # Modelo XNLI multilingüe (bueno para texto en español y otros idiomas)
        model_name = "joeddav/xlm-roberta-large-xnli"
        _PIPELINES[name] = pipeline("zero-shot-classification", model=model_name)
    elif name == "sentiment":
        # Modelo multilingüe para sentiment (nlptown es multiclass rating)
        # Alternativa: 'cardiffnlp/twitter-xlm-roberta-base-sentiment' (si quieres)
        model_name = "nlptown/bert-base-multilingual-uncased-sentiment"
        _PIPELINES[name] = pipeline("sentiment-analysis", model=model_name)
    else:
        raise ValueError(f"Pipeline desconocido: {name}")

    return _PIPELINES[name]


def detect_language(text):
    """Detecta el idioma principal del texto (langdetect)."""
    try:
        lang = detect(text)
        return lang
    except Exception:
        return "unknown"


def zero_shot_classify(text, candidate_labels, multi_label=False):
    """
    Clasificación zero-shot (devuelve etiquetas con score).
    - text: string
    - candidate_labels: list de etiquetas (strings). Ej: ['soporte','reserva','incidente']
    - multi_label: True si quieres permitir varias etiquetas simultáneas.
    Retorna dict con 'labels' y 'scores'.
    """
    pipe = get_pipeline("zero-shot")
    result = pipe(text, candidate_labels, multi_label=multi_label)
    return result


def sentiment_analysis(text):
    """
    Análisis de sentimiento multiclase (modelo nlptown devuelve 1-5 estrellas).
    Devuelve la predicción y score.
    """
    pipe = get_pipeline("sentiment")
    result = pipe(text)
    # result es lista; devolvemos el primero
    return result[0]


# ----- Ejecución como script (ejemplos) -----
if __name__ == "__main__":
    ejemplo1 = "Necesito reservar el laboratorio de computación para mañana a las 3pm."
    ejemplo2 = "Odio cuando el sistema no guarda mis cambios, es frustrante."
    candidatos = ["reserva", "soporte técnico", "apertura de aulas", "consulta general", "reclamo"]

    print("Idioma ejemplo1:", detect_language(ejemplo1))
    print("\nZero-shot (ejemplo1):")
    print(zero_shot_classify(ejemplo1, candidatos, multi_label=True))

    print("\nSentiment (ejemplo2):")
    print(sentiment_analysis(ejemplo2))

    # Ejemplo en español corto
    ejemplo3 = "La presentación fue excelente, gracias."
    print("\nSentiment (ejemplo3):")
    print(sentiment_analysis(ejemplo3))
