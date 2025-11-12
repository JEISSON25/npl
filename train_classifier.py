# train_classifier.py
"""
Script listo para copiar/pegar:
- Lee dataset.csv de forma robusta (varios encodings y separadores).
- Convierte a datasets.Dataset, split train/test.
- Preprocesa: mapear etiquetas a enteros, crear columna 'labels' (int).
- Tokeniza (truncation=True) y usa DataCollatorWithPadding para padding dinámico.
- Entrena con Trainer de Hugging Face y guarda modelo + tokenizador + label_mapping.json.
Compatible con instalaciones antiguas de `transformers` (usa TrainingArguments mínimo).
"""

import argparse
import os
import json
import pandas as pd
import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from sklearn.metrics import accuracy_score, f1_score

def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro")
    return {"accuracy": acc, "f1_macro": f1}

def try_read_csv(path):
    """
    Intentar leer CSV probando distintos encodings y separadores.
    Devuelve pandas.DataFrame con columnas 'text' y 'label' (o las asigna si no hay header).
    """
    encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
    seps = [",", ";", "\t", "|"]
    last_err = None
    for enc in encodings:
        for sep in seps:
            try:
                df = pd.read_csv(path, encoding=enc, sep=sep, engine="python")
                # eliminar filas vacías
                df = df.dropna(how="all")
                if df.shape[0] == 0:
                    continue
                # Normalizar nombres de columnas para búsqueda
                cols = [c.lower().strip() for c in df.columns.astype(str)]
                if "text" in cols and "label" in cols:
                    # renombrar columnas reales a 'text' y 'label'
                    col_map = {}
                    for i, c in enumerate(cols):
                        if c == "text":
                            col_map[df.columns[i]] = "text"
                        elif c == "label":
                            col_map[df.columns[i]] = "label"
                    df = df.rename(columns=col_map)
                    return df
                # Si no hay header pero hay >=2 columnas, asumir 1ª=texto, 2ª=label
                if df.shape[1] >= 2:
                    df2 = df.iloc[:, :2].copy()
                    df2.columns = ["text", "label"]
                    return df2
            except Exception as e:
                last_err = e
                continue
    raise ValueError(f"No se pudo leer el CSV con las estrategias probadas. Último error: {last_err}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="xlm-roberta-base", help="Modelo base (ej: xlm-roberta-base)")
    parser.add_argument("--dataset_file", default="dataset.csv", help="CSV con 'text' y 'label' (o 2 columnas).")
    parser.add_argument("--output_dir", default="./model_finetuned", help="Directorio donde guardar el modelo.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()

    # 1) Validaciones básicas
    if not os.path.exists(args.dataset_file):
        raise FileNotFoundError(f"No se encontró el archivo: {args.dataset_file} (cwd: {os.getcwd()})")

    # 2) Cargar CSV (robusto)
    print("Leyendo dataset:", args.dataset_file)
    df = try_read_csv(args.dataset_file)
    print(f"Dataset cargado: {df.shape[0]} filas, columnas: {list(df.columns)}")

    # 3) Asegurar columnas text y label
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("El CSV debe contener las columnas 'text' y 'label' (o al menos 2 columnas con texto y etiqueta).")

    # 4) Limpieza mínima
    df = df.dropna(subset=["text", "label"]).reset_index(drop=True)
    if df.shape[0] == 0:
        raise ValueError("El CSV no contiene filas válidas después de limpiar NaNs.")

    # 5) Mapeo de etiquetas a enteros
    labels = sorted(df["label"].unique().tolist())
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}
    print("Etiquetas detectadas:", labels)

    df["label_id"] = df["label"].map(label2id)

    # 6) Convertir a datasets.Dataset y split
    ds = Dataset.from_pandas(df[["text", "label_id", "label"]])
    split = ds.train_test_split(test_size=0.2, seed=42)
    train_ds = split["train"]
    test_ds = split["test"]
    print(f"Split realizado — train: {len(train_ds)} filas, test: {len(test_ds)} filas")

    # 7) Cargar tokenizer y modelo
    print("Cargando tokenizer y modelo base:", args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    # 8) Preparar 'labels' en entero y quitar columnas problemáticas
    def set_labels(example):
        # Asegurar entero simple en 'labels'
        example["labels"] = int(example["label_id"])
        return example

    train_ds = train_ds.map(set_labels)
    test_ds = test_ds.map(set_labels)

    # Eliminar columnas redundantes que puedan contener strings/listas
    cols_to_remove = [c for c in train_ds.column_names if c in ("label", "label_id", "__index_level_0__")]
    if cols_to_remove:
        train_ds = train_ds.remove_columns(cols_to_remove)
        test_ds = test_ds.remove_columns(cols_to_remove)

    print("Columnas finales del train dataset:", train_ds.column_names)

    # 9) Tokenizar — truncation=True (padding lo hará DataCollator)
    def preprocess(batch):
        return tokenizer(batch["text"], truncation=True, max_length=256)

    train_ds = train_ds.map(preprocess, batched=True)
    test_ds = test_ds.map(preprocess, batched=True)

    # Mostrar un ejemplo tokenizado (debug)
    sample_idx = 0
    sample = train_ds[sample_idx]
    print("Ejemplo tokenizado (train)[0] keys:", list(sample.keys()))
    # Asegurar que tenemos input_ids, attention_mask, labels
    if "input_ids" in sample:
        print("long input_ids:", len(sample["input_ids"]))
    if "labels" in sample:
        print("labels example:", sample["labels"])

    # 10) Data collator y TrainingArguments (versión mínima para evitar incompatibilidades)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        fp16=False,
    )

    # 11) Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # 12) Entrenamiento
    print("Iniciando entrenamiento...")
    trainer.train()

    # 13) Evaluación final
    print("Evaluando modelo en test set...")
    metrics = trainer.evaluate()
    print("Eval metrics:", metrics)

    # 14) Guardar artefactos
    os.makedirs(args.output_dir, exist_ok=True)
    print("Guardando modelo y tokenizer en:", args.output_dir)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    mapping = {"label2id": label2id, "id2label": id2label}
    with open(os.path.join(args.output_dir, "label_mapping.json"), "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)

    print("Hecho. Artefactos guardados en:", args.output_dir)

if __name__ == "__main__":
    main()
