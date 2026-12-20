"""FireMiner (FET445) — Ortak Veri Indirme, Temizleme ve Sabit Bolme Betigi.

Bu betik tum ekip uyeleri icin ayni veri temelini ve sabit tohumlu (seed=42)
katmanli %80 egitim / %20 test bolmesini uretir.

Ciktilar (data/ klasorunde):
- raw_schema_summary.json : 39 ham sutunun eksiklik/tur ozeti ve temizleme sayilari
- wildfires_clean.parquet : Missing/Undefined cikarilmis, temizlenmis tum veri
- wildfires_sample.parquet: 450.000 satirlik katmanli ortak orneklem
- split_indices.npz       : train_idx ve test_idx (sabit seed=42)
"""

from __future__ import annotations

import json
import sqlite3
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import StratifiedShuffleSplit

RANDOM_STATE = 42
SAMPLE_SIZE = 450_000
TEST_SIZE = 0.20

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SQLITE_NAME = "FPA_FOD_20170508.sqlite"

USFS_ZIP_URL = (
    "https://www.fs.usda.gov/rds/archive/products/"
    "RDS-2013-0009.4/RDS-2013-0009.4_SQLITE.zip"
)

SELECTED_COLUMNS = [
    "LATITUDE",
    "LONGITUDE",
    "FIRE_YEAR",
    "DISCOVERY_DOY",
    "STATE",
    "COUNTY",
    "OWNER_DESCR",
    "NWCG_REPORTING_AGENCY",
    "NWCG_REPORTING_UNIT_NAME",
    "SOURCE_SYSTEM_TYPE",
    "SOURCE_SYSTEM",
    "DISCOVERY_DATE",
    "DISCOVERY_TIME",
    "STAT_CAUSE_DESCR",
]


def find_or_download_sqlite(data_dir: Path) -> Path:
    """SQLite veritabanini yerelde bulur; yoksa Kaggle veya USFS'ten indirir."""
    data_dir.mkdir(parents=True, exist_ok=True)
    local_sqlite = data_dir / SQLITE_NAME
    if local_sqlite.exists():
        print(f"[OK] Yerel SQLite bulundu: {local_sqlite}")
        return local_sqlite

    # 1) kagglehub ile indirmeyi dene
    try:
        import kagglehub

        print("[INFO] kagglehub ile rtatman/188-million-us-wildfires indiriliyor...")
        dl_path = Path(kagglehub.dataset_download("rtatman/188-million-us-wildfires"))
        candidates = list(dl_path.rglob("*.sqlite"))
        if candidates:
            print(f"[OK] Kaggle'dan indirildi: {candidates[0]}")
            return candidates[0]
    except Exception as exc:
        print(f"[WARN] kagglehub basarisiz oldu ({exc}); resmi USFS arsivi deneniyor...")

    # 2) Resmi USFS (CC0 Public Domain) kaynagindan indir
    zip_path = data_dir / "RDS-2013-0009.4_SQLITE.zip"
    if not zip_path.exists():
        print(f"[INFO] USFS resmi arsivi indiriliyor: {USFS_ZIP_URL}")
        with requests.get(USFS_ZIP_URL, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            downloaded = 0
            with open(zip_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total and downloaded % (50 * 1024 * 1024) < (1024 * 1024):
                            pct = 100.0 * downloaded / total
                            print(f"  ... {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.1f}%)")
        print(f"[OK] Indirildi: {zip_path}")

    print("[INFO] ZIP arsivinden SQLite cikariliyor...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        sqlite_members = [m for m in zf.namelist() if m.lower().endswith(".sqlite")]
        if not sqlite_members:
            raise FileNotFoundError("ZIP icinde .sqlite dosyasi bulunamadi.")
        member = sqlite_members[0]
        with zf.open(member) as src, open(local_sqlite, "wb") as dst:
            while True:
                buf = src.read(4 * 1024 * 1024)
                if not buf:
                    break
                dst.write(buf)
    print(f"[OK] SQLite cikarildi: {local_sqlite}")
    return local_sqlite


def extract_schema_summary(conn: sqlite3.Connection) -> dict:
    """Fires tablosundaki tum 39 ham sutunun eksiklik ve temel ozetini cikarir."""
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(Fires)")
    cols_info = cur.fetchall()  # (cid, name, type, notnull, dflt_value, pk)

    cur.execute("SELECT COUNT(*) FROM Fires")
    total_rows = int(cur.fetchone()[0])

    # Tek sorguda tum sutunlarin NULL sayisini hesapla
    null_exprs = ", ".join(
        f'SUM(CASE WHEN "{c[1]}" IS NULL THEN 1 ELSE 0 END)' for c in cols_info
    )
    cur.execute(f"SELECT {null_exprs} FROM Fires")
    null_counts = cur.fetchone()

    columns_summary = []
    for info, n_null in zip(cols_info, null_counts):
        n_null_int = int(n_null or 0)
        columns_summary.append(
            {
                "name": info[1],
                "sqlite_type": info[2],
                "null_count": n_null_int,
                "null_pct": round(100.0 * n_null_int / total_rows, 3),
            }
        )

    cur.execute(
        "SELECT STAT_CAUSE_DESCR, COUNT(*) FROM Fires "
        "GROUP BY STAT_CAUSE_DESCR ORDER BY COUNT(*) DESC"
    )
    raw_class_counts = {str(k): int(v) for k, v in cur.fetchall()}

    return {
        "total_raw_rows": total_rows,
        "total_raw_columns": len(cols_info),
        "raw_class_counts": raw_class_counts,
        "columns": columns_summary,
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sqlite_path = find_or_download_sqlite(DATA_DIR)

    print("[INFO] SQLite baglaniliyor ve 39 sutun semasi ozetleniyor...")
    conn = sqlite3.connect(sqlite_path)
    try:
        schema_summary = extract_schema_summary(conn)

        cols_sql = ", ".join(f'"{c}"' for c in SELECTED_COLUMNS)
        print(f"[INFO] Secilen {len(SELECTED_COLUMNS)} sutun okunuyor...")
        df = pd.read_sql_query(f"SELECT {cols_sql} FROM Fires", conn)
    finally:
        conn.close()

    n_raw = len(df)
    print(f"[INFO] Okunan ham satir sayisi: {n_raw:,}")

    # 1) Missing/Undefined hedefini cikar
    missing_target_mask = df["STAT_CAUSE_DESCR"].isna() | (
        df["STAT_CAUSE_DESCR"] == "Missing/Undefined"
    )
    n_missing_target = int(missing_target_mask.sum())
    df = df.loc[~missing_target_mask].copy()

    # 2) Gecersiz koordinatlari temizle
    valid_coord_mask = (
        df["LATITUDE"].between(-90.0, 90.0) & df["LONGITUDE"].between(-180.0, 180.0)
    )
    n_invalid_coords = int((~valid_coord_mask).sum())
    df = df.loc[valid_coord_mask].copy()

    # 3) Tam tekrarlanan satirlari temizle
    n_before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_duplicates = n_before_dedup - len(df)

    # Tip iyilestirmeleri (bellek ve Parquet verimliligi icin)
    df["FIRE_YEAR"] = df["FIRE_YEAR"].astype("int16")
    df["DISCOVERY_DOY"] = df["DISCOVERY_DOY"].astype("float32")
    df["LATITUDE"] = df["LATITUDE"].astype("float32")
    df["LONGITUDE"] = df["LONGITUDE"].astype("float32")

    clean_path = DATA_DIR / "wildfires_clean.parquet"
    df.to_parquet(clean_path, index=False, compression="snappy")
    print(f"[OK] Temiz veri kaydedildi: {clean_path} ({len(df):,} satir)")

    # 4) Sabit seed ile katmanli ortak orneklem (450.000 satir)
    sss_sample = StratifiedShuffleSplit(
        n_splits=1, train_size=SAMPLE_SIZE, random_state=RANDOM_STATE
    )
    sample_idx, _ = next(sss_sample.split(df, df["STAT_CAUSE_DESCR"]))
    df_sample = df.iloc[sample_idx].reset_index(drop=True)

    sample_path = DATA_DIR / "wildfires_sample.parquet"
    df_sample.to_parquet(sample_path, index=False, compression="snappy")
    print(f"[OK] Ortak orneklem kaydedildi: {sample_path} ({len(df_sample):,} satir)")

    # 5) Sabit seed ile katmanli %80 egitim / %20 test bolmesi
    sss_split = StratifiedShuffleSplit(
        n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    train_idx, test_idx = next(
        sss_split.split(df_sample, df_sample["STAT_CAUSE_DESCR"])
    )
    split_path = DATA_DIR / "split_indices.npz"
    np.savez_compressed(
        split_path,
        train_idx=train_idx.astype(np.int32),
        test_idx=test_idx.astype(np.int32),
        random_state=np.int32(RANDOM_STATE),
    )
    print(
        f"[OK] Ortak bolme kaydedildi: {split_path} "
        f"(train={len(train_idx):,}, test={len(test_idx):,})"
    )

    schema_summary["cleaning"] = {
        "raw_rows": n_raw,
        "dropped_missing_undefined": n_missing_target,
        "dropped_invalid_coords": n_invalid_coords,
        "dropped_duplicates": n_duplicates,
        "clean_rows": len(df),
        "sample_rows": len(df_sample),
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "random_state": RANDOM_STATE,
    }
    schema_path = DATA_DIR / "raw_schema_summary.json"
    schema_path.write_text(
        json.dumps(schema_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[OK] Sema ve temizleme ozeti kaydedildi: {schema_path}")


if __name__ == "__main__":
    main()
