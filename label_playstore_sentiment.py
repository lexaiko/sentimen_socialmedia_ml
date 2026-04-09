import argparse
import re
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from transformers import pipeline

MODEL_NAME = "w11wo/indonesian-roberta-base-sentiment-classifier"


def clean_text(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@[A-Za-z0-9_]+", " ", text)
    text = re.sub(r"#[A-Za-z0-9_]+", " ", text)
    text = re.sub(r"[^0-9a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def run_labeling(
    input_csv: str,
    output_csv: str,
    text_column: str,
    batch_size: int,
    max_rows: int,
) -> None:
    df = pd.read_csv(input_csv)
    if text_column not in df.columns:
        raise ValueError(f"Kolom '{text_column}' tidak ditemukan di dataset.")

    if max_rows > 0:
        df = df.head(max_rows).copy()

    df["text_clean"] = df[text_column].fillna("").astype(str).apply(clean_text)

    # Hindari input kosong ke model agar inferensi tetap stabil.
    inference_texts = df["text_clean"].apply(lambda x: x if x else "kosong").tolist()

    classifier = pipeline(
        "sentiment-analysis",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        truncation=True,
        max_length=512,
    )

    labels = []
    scores = []

    for start in tqdm(range(0, len(inference_texts), batch_size), desc="Labeling"):
        batch = inference_texts[start : start + batch_size]
        preds = classifier(batch, batch_size=batch_size)

        for pred in preds:
            labels.append(str(pred["label"]).lower())
            scores.append(float(pred["score"]))

    result = pd.DataFrame(
        {
            "text_clean": df["text_clean"],
            "label": labels,
            "score": scores,
        }
    )

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)

    print("Selesai labeling")
    print(f"Model       : {MODEL_NAME}")
    print(f"Input file  : {input_csv}")
    print(f"Output file : {output_path}")
    print(f"Jumlah data : {len(result)}")
    print("Distribusi label:")
    print(result["label"].value_counts())


def main() -> None:
    parser = argparse.ArgumentParser(description="Labeling sentimen dataset")
    parser.add_argument(
        "--input",
        type=str,
        default="data/playstore_reviews_social.csv",
        help="Path CSV input",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/playstore_reviews_social_labeled.csv",
        help="Path CSV output",
    )
    parser.add_argument(
        "--text-column",
        type=str,
        default="content",
        help="Nama kolom teks sumber dari dataset",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Ukuran batch inferensi",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Batasi jumlah baris untuk uji cepat (0 = semua data)",
    )
    args = parser.parse_args()

    run_labeling(
        input_csv=args.input,
        output_csv=args.output,
        text_column=args.text_column,
        batch_size=args.batch_size,
        max_rows=args.max_rows,
    )


if __name__ == "__main__":
    main()
