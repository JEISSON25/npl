# classify_text.py
import argparse
import json
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="./model_finetuned")
    parser.add_argument("--text", default=None)
    args = parser.parse_args()

    # Cargar mapping
    import os
    mapping_file = os.path.join(args.model_dir, "label_mapping.json")
    if not os.path.exists(mapping_file):
        raise FileNotFoundError("No se encontró label_mapping.json en el model_dir")

    with open(mapping_file, "r", encoding="utf-8") as f:
        mapping = json.load(f)
    id2label = mapping["id2label"]

    # Cargar pipeline
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    nlp = pipeline("text-classification", model=model, tokenizer=tokenizer, return_all_scores=True)

    if args.text:
        texts = [args.text]
    else:
        # Ejemplo interactivo si no se pasa texto
        texts = [
            "Por favor, necesito reservar el aula para una charla.",
            "La puerta del laboratorio está atascada, por favor abran.",
            "No me llegan los correos del sistema, ayuda."
        ]

    for t in texts:
        res = nlp(t)[0]  # lista de scores
        # Ordenar por score descendente
        res_sorted = sorted(res, key=lambda x: x["score"], reverse=True)
        print("TEXTO:", t)
        for r in res_sorted:
            print(f"  {r['label']}: {r['score']:.4f}")
        print("------")

if __name__ == "__main__":
    main()
