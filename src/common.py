"""FireMiner (FET445) — Ortak Oznitelik Muhendisligi, On Isleme ve Degerlendirme Modulu.

Tum ekip uyeleri bu modulu kullanarak:
- Ayni 450.000 satirlik orneklemi ve sabit %80/%20 bolmeyi yukler,
- Ayni 8 turetilmis ozniteligi ve ColumnTransformer on isleyicisini kullanir,
- Ayni 5-katli katmanli capraz dogrulama (CV) ve 5 ortak metrikle adil karsilastirma yapar.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
N_SPLITS = 5
TARGET_COL = "STAT_CAUSE_DESCR"
ARSON_CLASS = "Arson"

RAW_FEATURE_COLS = [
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
]

NUMERIC_COLS = [
    "LATITUDE",
    "LONGITUDE",
    "FIRE_YEAR",
    "DISCOVERY_DOY",
    "DISCOVERY_HOUR",
    "DOY_SIN",
    "DOY_COS",
]

BINARY_COLS = [
    "DISCOVERY_TIME_MISSING",
    "IS_WEEKEND",
    "IS_JULY4_PERIOD",
]

CATEGORICAL_COLS = [
    "STATE",
    "COUNTY",
    "OWNER_DESCR",
    "NWCG_REPORTING_AGENCY",
    "NWCG_REPORTING_UNIT_NAME",
    "SOURCE_SYSTEM_TYPE",
    "SOURCE_SYSTEM",
    "DISCOVERY_MONTH",
    "DISCOVERY_DOW",
]

# Veri sozlugu ve sizinti belgeleme listeleri
LEAKAGE_COLS = [
    "STAT_CAUSE_CODE",
    "CONT_DATE",
    "CONT_DOY",
    "CONT_TIME",
    "FIRE_SIZE",
    "FIRE_SIZE_CLASS",
]

ID_COLS = [
    "OBJECTID",
    "FOD_ID",
    "FPA_ID",
    "LOCAL_FIRE_REPORT_ID",
    "LOCAL_INCIDENT_ID",
    "FIRE_CODE",
    "ICS_209_INCIDENT_NUMBER",
    "MTBS_ID",
    "NWCG_REPORTING_UNIT_ID",
    "SOURCE_REPORTING_UNIT",
    "SOURCE_REPORTING_UNIT_NAME",
]

NAME_COLS = [
    "FIRE_NAME",
    "ICS_209_NAME",
    "MTBS_FIRE_NAME",
    "COMPLEX_NAME",
]

REDUNDANT_COLS = [
    "OWNER_CODE",
    "FIPS_CODE",
    "FIPS_NAME",
    "Shape",
]

# ABD bolge eslemesi (hata analizi ve bolgesel performans raporu icin)
US_REGION_MAP = {
    # West
    "AK": "West", "AZ": "West", "CA": "West", "CO": "West", "HI": "West",
    "ID": "West", "MT": "West", "NM": "West", "NV": "West", "OR": "West",
    "UT": "West", "WA": "West", "WY": "West",
    # South
    "AL": "South", "AR": "South", "DC": "South", "DE": "South", "FL": "South",
    "GA": "South", "KY": "South", "LA": "South", "MD": "South", "MS": "South",
    "NC": "South", "OK": "South", "SC": "South", "TN": "South", "TX": "South",
    "VA": "South", "WV": "South",
    # Midwest
    "IA": "Midwest", "IL": "Midwest", "IN": "Midwest", "KS": "Midwest",
    "MI": "Midwest", "MN": "Midwest", "MO": "Midwest", "ND": "Midwest",
    "NE": "Midwest", "OH": "Midwest", "SD": "Midwest", "WI": "Midwest",
    # Northeast
    "CT": "Northeast", "MA": "Northeast", "ME": "Northeast", "NH": "Northeast",
    "NJ": "Northeast", "NY": "Northeast", "PA": "Northeast", "RI": "Northeast",
    "VT": "Northeast",
    # Territories
    "PR": "Territory",
}


class WildfireFeatureEngineer(BaseEstimator, TransformerMixin):
    """Ham FPA FOD sutunlarindan 8 turetilmis oznitelik uretir (durumsuz/sizintisiz)."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "WildfireFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # 1) DISCOVERY_TIME -> saat (0-23) ve eksiklik bayragi
        raw_time = df["DISCOVERY_TIME"]
        df["DISCOVERY_TIME_MISSING"] = raw_time.isna().astype(np.int8)
        time_num = pd.to_numeric(raw_time, errors="coerce")
        hour = np.floor(time_num / 100.0)
        hour = hour.where((hour >= 0) & (hour <= 23), np.nan)
        df["DISCOVERY_HOUR"] = hour.astype(np.float32)

        # 2) DISCOVERY_DOY -> dongusel sin/cos
        doy = pd.to_numeric(df["DISCOVERY_DOY"], errors="coerce")
        angle = 2.0 * np.pi * doy / 365.25
        df["DOY_SIN"] = np.sin(angle).astype(np.float32)
        df["DOY_COS"] = np.cos(angle).astype(np.float32)

        # 3) DISCOVERY_DATE (Jülyen gün sayısı) -> ay, haftanin gunu, hafta sonu, 4 Temmuz
        dt = pd.to_datetime(
            pd.to_numeric(df["DISCOVERY_DATE"], errors="coerce"),
            unit="D",
            origin="julian",
            errors="coerce",
        )
        df["DISCOVERY_MONTH"] = dt.dt.month.fillna(-1).astype(int).astype(str)
        df["DISCOVERY_DOW"] = dt.dt.dayofweek.fillna(-1).astype(int).astype(str)
        df["IS_WEEKEND"] = dt.dt.dayofweek.isin([5, 6]).astype(np.int8)
        df["IS_JULY4_PERIOD"] = (
            (dt.dt.month == 7) & (dt.dt.day >= 1) & (dt.dt.day <= 7)
        ).astype(np.int8)

        # Kategorik sutunlari tutarli string'e cevir (None/NaN korunur)
        for col in CATEGORICAL_COLS:
            df[col] = df[col].where(df[col].notna(), np.nan)
            mask = df[col].notna()
            df.loc[mask, col] = df.loc[mask, col].astype(str)

        return df[NUMERIC_COLS + BINARY_COLS + CATEGORICAL_COLS]


def build_preprocessor(
    scale_numeric: bool = True,
    max_categories: int = 40,
    min_frequency: float = 0.002,
    sparse_output: bool = True,
) -> Pipeline:
    """Ortak oznitelik muhendisligi + ColumnTransformer on isleyici pipeline'i."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    bin_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))])

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="Bilinmiyor")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=min_frequency,
                    max_categories=max_categories,
                    sparse_output=sparse_output,
                    dtype=np.float32,
                ),
            ),
        ]
    )

    col_tx = ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_COLS),
            ("bin", bin_pipe, BINARY_COLS),
            ("cat", cat_pipe, CATEGORICAL_COLS),
        ],
        remainder="drop",
        sparse_threshold=0.3 if sparse_output else 0.0,
    )

    return Pipeline(
        [
            ("fe", WildfireFeatureEngineer()),
            ("ct", col_tx),
        ]
    )


def load_common_split(
    data_dir: str | Path = "data",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Ortak orneklemi ve kilitli %80 egitim / %20 test bolmesini yukler."""
    data_path = Path(data_dir)
    df = pd.read_parquet(data_path / "wildfires_sample.parquet")
    splits = np.load(data_path / "split_indices.npz")
    train_idx = splits["train_idx"]
    test_idx = splits["test_idx"]

    X_train = df.iloc[train_idx][RAW_FEATURE_COLS].reset_index(drop=True)
    y_train = df.iloc[train_idx][TARGET_COL].reset_index(drop=True)
    X_test = df.iloc[test_idx][RAW_FEATURE_COLS].reset_index(drop=True)
    y_test = df.iloc[test_idx][TARGET_COL].reset_index(drop=True)
    return X_train, X_test, y_train, y_test


def get_cv(n_splits: int = N_SPLITS, random_state: int = RANDOM_STATE) -> StratifiedKFold:
    """Ortak katmanli k-katli capraz dogrulama nesnesini dondurur."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def compute_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    classes: np.ndarray,
) -> dict[str, float]:
    """5 ortak siniflandirma metrigini hesaplar."""
    metrics = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "arson_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=[ARSON_CLASS],
                average="macro",
                zero_division=0,
            )
        ),
    }
    if y_proba is not None:
        metrics["roc_auc_ovr"] = float(
            roc_auc_score(
                y_true,
                y_proba,
                multi_class="ovr",
                average="macro",
                labels=classes,
            )
        )
    else:
        metrics["roc_auc_ovr"] = float("nan")
    return metrics


def evaluate_cv(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold | None = None,
    verbose: bool = True,
    label: str = "",
) -> dict[str, Any]:
    """Verilen pipeline'i katmanlar icinde egitir ve ortalama ± ss metriklerini dondurur."""
    if cv is None:
        cv = get_cv()

    fold_metrics: list[dict[str, float]] = []
    train_f1s: list[float] = []
    fit_times: list[float] = []
    n_selected_list: list[int] = []

    for fold_i, (tr_idx, va_idx) in enumerate(cv.split(X, y), start=1):
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_va, y_va = X.iloc[va_idx], y.iloc[va_idx]

        est = clone(estimator)
        t0 = time.perf_counter()
        est.fit(X_tr, y_tr)
        elapsed = time.perf_counter() - t0
        fit_times.append(elapsed)

        # Eger pipeline icinde 'selector' adimi varsa secilen oznitelik sayisini kaydet
        if hasattr(est, "named_steps") and "selector" in est.named_steps:
            sel = est.named_steps["selector"]
            if hasattr(sel, "get_support"):
                n_selected_list.append(int(sel.get_support().sum()))

        y_va_pred = est.predict(X_va)
        y_va_proba = est.predict_proba(X_va) if hasattr(est, "predict_proba") else None
        classes = est.classes_

        m = compute_metrics(y_va, y_va_pred, y_va_proba, classes)
        fold_metrics.append(m)

        # Asiri ogrenme farki icin egitim macro-F1
        y_tr_pred = est.predict(X_tr)
        train_f1s.append(float(f1_score(y_tr, y_tr_pred, average="macro", zero_division=0)))

    summary: dict[str, Any] = {
        "train_macro_f1_mean": float(np.mean(train_f1s)),
        "train_macro_f1_std": float(np.std(train_f1s, ddof=1)),
        "fit_time_mean_sec": float(np.mean(fit_times)),
        "fit_time_total_sec": float(np.sum(fit_times)),
        "n_features_selected_mean": float(np.mean(n_selected_list)) if n_selected_list else None,
        "folds": fold_metrics,
    }
    for key in ["macro_f1", "balanced_accuracy", "accuracy", "roc_auc_ovr", "arson_recall"]:
        vals = [fm[key] for fm in fold_metrics]
        summary[f"{key}_mean"] = float(np.mean(vals))
        summary[f"{key}_std"] = float(np.std(vals, ddof=1))

    if verbose:
        tag = f"[{label}] " if label else ""
        print(
            f"{tag}CV macro-F1={summary['macro_f1_mean']:.4f}±{summary['macro_f1_std']:.4f} | "
            f"BalAcc={summary['balanced_accuracy_mean']:.4f}±{summary['balanced_accuracy_std']:.4f} | "
            f"Acc={summary['accuracy_mean']:.4f}±{summary['accuracy_std']:.4f} | "
            f"AUC={summary['roc_auc_ovr_mean']:.4f}±{summary['roc_auc_ovr_std']:.4f} | "
            f"ArsonRec={summary['arson_recall_mean']:.4f}±{summary['arson_recall_std']:.4f} | "
            f"TrainF1={summary['train_macro_f1_mean']:.4f} | "
            f"Time={summary['fit_time_mean_sec']:.1f}s/fold"
        )
    return summary
