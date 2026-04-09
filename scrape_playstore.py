import argparse
import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd
from google_play_scraper import Sort, reviews


DEFAULT_APPS: Dict[str, str] = {
    "com.twitter.android": "X",
    "com.instagram.android": "Instagram",
    "com.facebook.katana": "Facebook",
}


def fetch_reviews_for_app(
    app_id: str,
    app_name: str,
    total: int,
    lang: str,
    country: str,
    sleep_seconds: float,
) -> List[dict]:
    """Fetch reviews in batches using continuation token until total is reached."""
    rows: List[dict] = []
    token = None

    while len(rows) < total:
        batch_size = min(200, total - len(rows))
        result, token = reviews(
            app_id,
            lang=lang,
            country=country,
            sort=Sort.NEWEST,
            count=batch_size,
            continuation_token=token,
        )

        if not result:
            break

        for item in result:
            rows.append(
                {
                    "app_id": app_id,
                    "app_name": app_name,
                    "review_id": item.get("reviewId", ""),
                    "user_name": item.get("userName", ""),
                    "score": item.get("score", 0),
                    "content": item.get("content", ""),
                    "thumbs_up_count": item.get("thumbsUpCount", 0),
                    "review_created": item.get("at"),
                    "replied_at": item.get("repliedAt"),
                    "reply_content": item.get("replyContent", ""),
                    "app_version": item.get("appVersion", ""),
                }
            )

        if token is None:
            break

        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    return rows


def parse_app_pairs(raw_values: List[str]) -> Dict[str, str]:
    """Parse repeated --app argument in the format app_id=Display Name."""
    parsed: Dict[str, str] = {}
    for raw in raw_values:
        if "=" not in raw:
            raise ValueError(f"Format --app salah: '{raw}'. Gunakan app_id=Nama App")
        app_id, app_name = raw.split("=", 1)
        app_id = app_id.strip()
        app_name = app_name.strip()
        if not app_id or not app_name:
            raise ValueError(f"Format --app tidak valid: '{raw}'")
        parsed[app_id] = app_name
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scrape ulasan aplikasi dari Google Play Store"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/playstore_reviews_games.csv",
        help="Path file output CSV",
    )
    parser.add_argument(
        "--per-app",
        type=int,
        default=3500,
        help="Jumlah review per aplikasi",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="id",
        help="Bahasa review (contoh: id, en)",
    )
    parser.add_argument(
        "--country",
        type=str,
        default="id",
        help="Kode negara Play Store (contoh: id, us)",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.2,
        help="Delay antar request batch (detik)",
    )
    parser.add_argument(
        "--app",
        action="append",
        default=[],
        help="App custom format app_id=Nama App. Bisa dipanggil berulang.",
    )
    args = parser.parse_args()

    app_map = DEFAULT_APPS.copy()
    if args.app:
        app_map = parse_app_pairs(args.app)

    all_rows: List[dict] = []
    print("Mulai scraping ulasan Play Store...")

    for app_id, app_name in app_map.items():
        print(f"- Mengambil {args.per_app} review: {app_name} ({app_id})")
        rows = fetch_reviews_for_app(
            app_id=app_id,
            app_name=app_name,
            total=args.per_app,
            lang=args.lang,
            country=args.country,
            sleep_seconds=args.sleep,
        )
        print(f"  Berhasil dapat {len(rows)} review")
        all_rows.extend(rows)

    if not all_rows:
        raise RuntimeError("Tidak ada data review yang berhasil diambil.")

    df = pd.DataFrame(all_rows)
    df["review_created"] = pd.to_datetime(df["review_created"], errors="coerce")
    df["replied_at"] = pd.to_datetime(df["replied_at"], errors="coerce")

    # Buang duplikat berdasarkan kombinasi app_id + review_id bila ada pengulangan data.
    df = df.drop_duplicates(subset=["app_id", "review_id"]).reset_index(drop=True)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, quoting=csv.QUOTE_MINIMAL)

    print("\nSelesai")
    print(f"Total review: {len(df)}")
    print(f"Output CSV : {output_path}")
    print("Distribusi rating:")
    print(df["score"].value_counts().sort_index())
    print(f"Waktu simpan: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
