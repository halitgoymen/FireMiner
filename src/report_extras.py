"""FireMiner (FET445) — Final raporundaki ek sayıları ve ekip karşılaştırma grafiğini üretir.

    python src/report_extras.py            # ekip grafiği + ek veri sayıları (saniyeler)
    python src/report_extras.py --secim    # üç seçim yönteminin tuttuğu öznitelikler
    python src/report_extras.py --zaman    # 1992-2011 -> 2012-2015 denemesi (birkaç dakika)

Yalnızca eğitim kümesi ve results/ içindeki kayıtlı sonuçlar kullanılır. Tek istisna, tekrar
denetiminde test satırlarının konum ve tarihlerine bakılmasıdır; test etiketi kullanılmaz.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.common import (  # noqa: E402
    RANDOM_STATE, US_REGION_MAP, WildfireFeatureEngineer, build_preprocessor, compute_metrics, load_common_split,
)

UYELER = [("mert", "Mert Ali Kızılkaya (L1)", "#2a7fe0"), ("halit", "Halit Göymen (MI)", "#f3722c"),
          ("efe", "Efe Yaman Sir (ağaç)", "#0a9a78")]


def ekip_grafigi() -> None:
    """Bütün modellerin 5 katlı ÇD Macro-F1 değerini tek grafikte gösterir."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    satirlar = []
    for dosya, _, renk in UYELER:
        df = pd.read_csv(ROOT / "results" / f"{dosya}_model_comparison.csv")
        for _, r in df.iterrows():
            if r["Aile"] == "Kukla" and dosya != "mert":
                continue
            ort, ss = map(float, r["CV Macro-F1"].split(" ± "))
            ad = r["Model"].split(" (")[0]
            tumu = "185" in r["Oznitelik Alt Kumesi"]
            satirlar.append((ort, ss, f"{ad}, {185 if tumu else 92}", "#8a8f98" if r["Aile"] == "Kukla" else renk))
    satirlar.sort()
    fig, ax = plt.subplots(figsize=(9, 7.2))
    for i, (ort, ss, _, renk) in enumerate(satirlar):
        ax.barh(i, ort, xerr=ss, color=renk, height=0.68, error_kw={"lw": 1, "ecolor": "#333"})
        ax.text(ort + ss + 0.004, i, f"{ort:.3f}".replace(".", ","), va="center", fontsize=9, color="#333",
                bbox={"fc": "white", "ec": "none", "pad": 1})
    ax.set_yticks(range(len(satirlar)), [s[2] for s in satirlar], fontsize=9)
    ax.axvline(0.30, color="#333", ls="--", lw=1)
    ax.text(0.302, 0.0, "hedef: 0,30", fontsize=9, va="center", color="#333")
    ax.set_xlim(0, 0.44)
    ax.set_ylim(-0.7, len(satirlar) - 0.3)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    ax.set_xlabel("Macro-F1 (5 katlı ÇD ortalaması ± ss, 0–1)")
    ax.set_ylabel("Model ve öznitelik sayısı")
    ax.set_title("Ekipteki bütün modellerin karşılaştırması")
    ax.grid(axis="x", color="#ddd", lw=0.7)
    ax.set_axisbelow(True)
    for k in ("top", "right", "left"):
        ax.spines[k].set_visible(False)
    renkler = [(ad, renk) for _, ad, renk in UYELER] + [("Kukla model", "#8a8f98")]
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=r) for _, r in renkler], [a for a, _ in renkler],
              loc="lower right", bbox_to_anchor=(1, 0.06), fontsize=9, frameon=True)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "rapor_01_ekip_karsilastirma.png", dpi=180)
    print("[OK] figures/rapor_01_ekip_karsilastirma.png")


def veri_sayilari(X: pd.DataFrame, X_test: pd.DataFrame, y: pd.Series) -> None:
    F = WildfireFeatureEngineer().transform(X)
    bolge = X["STATE"].map(US_REGION_MAP)
    yuzde = lambda s: (100 * s).round(1).to_dict()  # noqa: E731
    print("Bölge payı %:", yuzde(bolge.value_counts(normalize=True)))
    print("Bölge x neden %:\n", (100 * pd.crosstab(bolge, y, normalize="index")).round(1).T.to_string())
    print("1-7 Temmuz payı %:", yuzde(F["IS_JULY4_PERIOD"].groupby(y).mean()))
    print("Hafta sonu payı %:", yuzde(F["IS_WEEKEND"].groupby(y).mean()))
    print("Yaz (152-243. gün) payı %:", yuzde(F["DISCOVERY_DOY"].between(152, 243).groupby(y).mean()))
    print("Eksik saat %:", yuzde(X["DISCOVERY_TIME"].isna().groupby(y).mean()))
    anahtar = lambda d: d["DISCOVERY_DATE"].astype(str) + d["LATITUDE"].round(2).astype(str) + d["LONGITUDE"].round(2).astype(str)  # noqa: E731,E501
    print(f"Eğitimde aynı gün ve ~1 km içinde komşusu olan test satırı: %{100 * anahtar(X_test).isin(set(anahtar(X))).mean():.2f}")


def secilen_oznitelikler(X: pd.DataFrame, y: pd.Series) -> None:
    """Efe'nin ve Halit'in seçicilerini not defterlerindeki ayarlarla eğitim kümesinde kurar."""
    from scipy import sparse
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.model_selection import train_test_split

    prep = build_preprocessor(scale_numeric=True)
    Z = prep.fit_transform(X, y)
    ad = prep.named_steps["ct"].get_feature_names_out()
    agac = ExtraTreesClassifier(30, max_depth=14, min_samples_leaf=30, max_samples=0.30, bootstrap=True,
                                class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE).fit(Z, y)
    idx, _ = train_test_split(np.arange(len(y)), train_size=40_000, stratify=y, random_state=RANDOM_STATE)
    Zm = Z[idx].toarray() if sparse.issparse(Z) else Z[idx]
    ikili = np.array([len(np.unique(Zm[:, j])) <= 2 for j in range(Zm.shape[1])])
    mi = mutual_info_classif(Zm, y.iloc[idx], discrete_features=ikili, random_state=RANDOM_STATE, n_jobs=-1)
    kume = {
        "L1": set(json.loads((ROOT / "results/mert_results.json").read_text(encoding="utf-8"))["selected_features"]),
        "Agac": set(ad[np.argsort(-agac.feature_importances_)[:92]]),
        "MI": set(ad[np.argsort(-mi)[:92]]),
    }
    cikti = {"ortak": sorted(set.intersection(*kume.values()))} | {k: sorted(v) for k, v in kume.items()}
    (ROOT / "results/rapor_secilen_oznitelikler.json").write_text(
        json.dumps(cikti, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Ortak:", len(cikti["ortak"]), {f"{a}-{b}": len(kume[a] & kume[b]) for a, b in (("L1", "Agac"), ("L1", "MI"), ("Agac", "MI"))})


def zaman_denemesi(X: pd.DataFrame, y: pd.Series) -> None:
    """Random Forest (alfa=0,5): eski yıllarla eğitip yeni yıllarda ölçer; aynı boyutta rastgele bölmeyle kıyaslar."""
    from sklearn.ensemble import RandomForestClassifier

    ayar = json.loads((ROOT / "results/mert_results.json").read_text(encoding="utf-8"))["best_params"]["RandomForest"]
    eski = (X["FIRE_YEAR"] <= 2011).to_numpy()
    karisik = np.random.default_rng(0).permutation(len(y))
    for ad, tr, te in (("1992-2011 -> 2012-2015", np.flatnonzero(eski), np.flatnonzero(~eski)),
                       ("rastgele, aynı boyut", karisik[: eski.sum()], karisik[eski.sum():])):
        prep = build_preprocessor(scale_numeric=False)
        ytr = y.iloc[tr]
        n_c = ytr.value_counts()
        w = ytr.map((len(ytr) / (len(n_c) * n_c)) ** 0.5).to_numpy()
        rf = RandomForestClassifier(150, max_samples=0.5, n_jobs=-1, random_state=RANDOM_STATE, **ayar)
        rf.fit(prep.fit_transform(X.iloc[tr], ytr), ytr, sample_weight=w)
        Z = prep.transform(X.iloc[te])
        m = compute_metrics(y.iloc[te], rf.predict(Z), rf.predict_proba(Z), rf.classes_)
        print(f"{ad} ({len(tr):,} / {len(te):,}):", {k: round(v, 4) for k, v in m.items()}, flush=True)


if __name__ == "__main__":
    X_train, X_test, y_train, _ = load_common_split(ROOT / "data")
    if "--zaman" in sys.argv:
        zaman_denemesi(X_train, y_train)
    elif "--secim" in sys.argv:
        secilen_oznitelikler(X_train, y_train)
    else:
        ekip_grafigi()
        veri_sayilari(X_train, X_test, y_train)
