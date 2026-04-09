# Submission Checklist - Analisis Sentimen

## File Inti untuk Review
- `model_training.ipynb` (sudah dieksekusi, berisi output)
- `scrape_playstore.py`
- `label_playstore_sentiment.py`
- `requirements.txt`
- `data/playstore_reviews_social_12k.csv`
- `data/playstore_reviews_social_12k_labeled.csv`
- `artifacts/best_sentiment_model.joblib`
- `artifacts/experiment_results_full.json`
- `artifacts/sample_inference_predictions.csv`

## Cara Jalankan Ulang (Opsional)
1. Scraping data
   - `python scrape_playstore.py --per-app 4000 --app com.instagram.android=Instagram --app com.twitter.android=X --app com.facebook.katana=Facebook --output data/playstore_reviews_social_12k.csv`
2. Labeling
   - `python label_playstore_sentiment.py --input data/playstore_reviews_social_12k.csv --output data/playstore_reviews_social_12k_labeled.csv --batch-size 64`
3. Training + evaluasi + save artifact
   - Jalankan semua cell di `model_training.ipynb`

## Catatan
- Dataset sumber: ulasan Play Store untuk Instagram, X, Facebook.
- Model terbaik terbaru tersimpan di folder `artifacts`.
