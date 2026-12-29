# FireMiner — ABD Orman Yangınlarının Çıkış Nedenini Tahmin Etme (FET445)

**Ders:** Veri Madenciliği (FET445) — Dr. Yıldız Karadayı  
**Ekip:** FireMiner
- Halit Göymen (`23040301091`)
- Efe Yaman Sir (`23040301057`)
- Mert Ali Kızılkaya (`23040301051`)

**Araştırma Sorusu:** *Bir orman yangınının çıkış nedeni, yalnızca keşif anında bilinen bilgilerle (konum, tarih/saat, arazi sahibi, raporlayan kurum) tahmin edilebilir mi?*  
**Rota:** Çok Sınıflı Sınıflandırma (12 yangın nedeni; `Missing/Undefined` çıkarılmıştır)  
**Sunum videosu:** <https://youtu.be/j4juCnfODLY>

---

## 1. Veri Seti ve Atıf

Bu projede **1.88 Million US Wildfires (FPA FOD, 4. sürüm, 1992–2015)** veri seti kullanılmaktadır (Lisans: **CC0: Public Domain**). Projede kullanılan 450.000 satırlık temizlenmiş örneklem depodadır: `data/wildfires_sample.parquet` (8,4 MB). Bütün not defterleri bu dosyayı okur. Ham SQLite dosyası (~796 MB) GitHub'ın 100 MB sınırını aştığı için depoda saklanmaz; `src/prepare_data.py` betiği onu otomatik olarak indirir ve temizler.

- [1] K. C. Short, "Spatial wildfire occurrence data for the United States, 1992–2015 [FPA_FOD_20170508]," 4. sürüm, Forest Service Research Data Archive, Fort Collins, CO, ABD, 2017. Erişim: https://doi.org/10.2737/RDS-2013-0009.4
- [2] R. Tatman, "1.88 Million US Wildfires," Kaggle. Erişim: https://www.kaggle.com/datasets/rtatman/188-million-us-wildfires
- [3] J. K. Balch, B. A. Bradley, J. T. Abatzoglou, R. C. Nagy, E. J. Fusco ve A. L. Mahood, "Human-started wildfires expand the fire niche across the United States," *Proc. Natl. Acad. Sci. USA*, cilt 114, sayı 11, ss. 2946–2951, 2017.

---

## 2. Depo Yapısı

```text
.
├── src/
│   ├── prepare_data.py              # Veri indirme, temizleme, 450k orneklem ve sabit bolme (seed=42)
│   ├── common.py                    # Ortak oznitelik muhendisligi, ColumnTransformer, 5-katli CV ve metrikler
│   └── report_extras.py             # Final raporundaki ek sayilar ve ekip karsilastirma grafigi
├── data/
│   ├── wildfires_sample.parquet     # Projede kullanilan 450.000 satirlik temizlenmis veri (8,4 MB)
│   ├── raw_schema_summary.json      # 39 ham sutunun eksiklik/sema ozeti ve temizleme istatistikleri
│   └── split_indices.npz            # Tum ekip uyelerinin kullandigi sabit %80 egitim / %20 test indeksleri
├── figures/                         # EDA haritalari ve modelleme grafikleri (150 DPI PNG)
├── results/                         # Karsilastirma tablolari (CSV ve JSON)
├── EfeYamanSir_23040301057_FireMiner_FET445_1.ipynb  # Veri sozlugu, EDA ve cografi haritalar
├── EfeYamanSir_23040301057_FireMiner_FET445_2.ipynb  # Gomulu agac secimi ve modelleme (Kukla->Temel->Topluluk)
├── EfeYamanSir_23040301057_FireMiner_FET445_ReportDraft.md  # Final raporu icin Efe'nin bolum taslagi
├── HalitGoymen_23040301091_FireMiner_FET445_1.ipynb  # Mutual Information filtresi ve modelleme
├── HalitGoymen_23040301091_FireMiner_FET445_ReportDraft.md  # Final raporu icin Halit'in bolum taslagi
├── MertAliKizilkaya_23040301051_FireMiner_FET445_1.ipynb  # L1 (Lasso) secimi, sinif agirligi ve modelleme
├── MertAliKizilkaya_23040301051_FireMiner_FET445_ReportDraft.md  # Final raporu icin Mert'in bolum taslagi
├── MertAliKizilkaya_23040301051_FireMiner_FET445_ProjectOutline.pdf  # Proje Onerisi
├── MertAliKizilkaya_23040301051_FireMiner_FET445_ProjectReport.pdf   # Final raporu (Word dosyasi: .docx)
├── EfeYamanSir_23040301057_FireMiner_FET445_Presentation.pptx  # PowerPoint sunumu
├── EfeYamanSir_23040301057_FireMiner_FET445_Presentation.mp4   # Sunum videosu
├── requirements.txt
└── README.md
```

---

## 3. Yeniden Üretilebilirlik ve Çalıştırma Sırası

Tüm kodlar **göreli veri yolları** ve sabit tohum (`RANDOM_STATE = 42`) kullanır.

### Adım 1 — Sanal ortam ve bağımlılıklar
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Adım 2 — Veri setini indir ve ortak bölmeyi oluştur (isteğe bağlı)
Kullanılan örneklem ve bölme indeksleri depoda hazırdır; doğrudan Adım 3'e geçilebilir. Veriyi ham dosyadan yeniden üretmek için:
```powershell
python src/prepare_data.py
```
Bu komut veriyi Kaggle (`kagglehub`) veya resmi USFS arşivinden indirir; `Missing/Undefined` (166.723) ve tam tekrarları (14.248) temizler; sabit `seed=42` ile 450.000 satırlık ortak örneklemi (`data/wildfires_sample.parquet`) ve %80 eğitim (360.000) / %20 kilitli test (90.000) bölmesini (`data/split_indices.npz`) üretir.

### Adım 3 — Not defterlerini sırayla çalıştır
1. **Veri Sözlüğü, EDA ve Coğrafi Haritalar:**
   ```powershell
   jupyter nbconvert --to notebook --execute --inplace EfeYamanSir_23040301057_FireMiner_FET445_1.ipynb
   ```
2. **Öznitelik Seçimi, Modelleme ve Karşılaştırma (Efe Yaman Sir — Gömülü Ağaç Seçimi):**
   ```powershell
   jupyter nbconvert --to notebook --execute --inplace EfeYamanSir_23040301057_FireMiner_FET445_2.ipynb
   ```
3. **Öznitelik Seçimi, Modelleme ve Karşılaştırma (Halit Göymen — Mutual Information Filtresi):**
   ```powershell
   jupyter nbconvert --to notebook --execute --inplace HalitGoymen_23040301091_FireMiner_FET445_1.ipynb
   ```
4. **Öznitelik Seçimi, Modelleme ve Karşılaştırma (Mert Ali Kızılkaya — L1/Lasso):** Ekip tablosu için `results/` içindeki Efe ve Halit sonuçlarını okur; bu yüzden en son çalıştırılır.
   ```powershell
   jupyter nbconvert --to notebook --execute --inplace MertAliKizilkaya_23040301051_FireMiner_FET445_1.ipynb
   ```

### Adım 4 — Final raporundaki ek sayılar
```powershell
python src/report_extras.py
```
Seçilen öznitelik listeleri için `--secim`, zaman denemesi için `--zaman` eklenir.

---

## 4. Ortak Değerlendirme Protokolü (Tüm Ekip Üyeleri)

- **Bölme:** Katmanlı %80 eğitim (360.000) / %20 kilitli test (90.000), `random_state=42` (`data/split_indices.npz`).
- **Çapraz Doğrulama:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- **Ölçütler:**
  - **Birincil:** `Macro-F1`
  - **Yardımcı:** `Balanced Accuracy`, `Accuracy`, `ROC-AUC (OvR, macro)`, `Arson Recall`
- **Sızıntısızlık:** Tüm eksik değer doldurma, ölçekleme, nadir kategori birleştirme, one-hot kodlama ve bireysel öznitelik seçimi yalnızca eğitim katmanları içinde `scikit-learn Pipeline` ile öğrenilir.

---

## 5. Özet Sonuçlar (Efe Yaman Sir — Gömülü Ağaç Seçimi)

| Model | Öznitelik Kümesi | CV Macro-F1 | CV Bal. Acc | Test Macro-F1 | Test ROC-AUC | Test Arson Rec |
|---|---|---|---|---|---|---|
| DummyClassifier (`most_frequent`) | Tümü (185) | 0.0335 ± 0.0000 | 0.0833 ± 0.0000 | 0.0335 | 0.5000 | 0.0000 |
| LogisticRegression (`C=2.0`) | Gömülü Ağaç (92) | 0.2516 ± 0.0018 | 0.3859 ± 0.0053 | 0.2482 | 0.8068 | 0.2952 |
| LogisticRegression (`C=2.0`) | Tümü (185) | 0.2680 ± 0.0015 | 0.4035 ± 0.0054 | 0.2664 | 0.8194 | 0.3557 |
| DecisionTree (Ayarlı) | Gömülü Ağaç (92) | 0.2804 ± 0.0014 | 0.3922 ± 0.0058 | 0.2831 | 0.7629 | 0.4041 |
| DecisionTree (Ayarlı) | Tümü (185) | 0.2816 ± 0.0021 | 0.3949 ± 0.0082 | 0.2840 | 0.7640 | 0.4060 |
| RandomForest (Ayarlı) | Tümü (185) | 0.3075 ± 0.0014 | 0.4322 ± 0.0036 | 0.3078 | 0.8370 | 0.3964 |
| RandomForest (Ayarlı) | Gömülü Ağaç (92) | 0.3130 ± 0.0016 | 0.4320 ± 0.0037 | 0.3139 | 0.8386 | 0.4064 |
| HistGradientBoosting (Ayarlı) | Gömülü Ağaç (92) | 0.3302 ± 0.0019 | 0.4597 ± 0.0043 | 0.3310 | 0.8567 | 0.4756 |
| **HistGradientBoosting (Ayarlı)** | **Tümü (185)** | **0.3311 ± 0.0016** | **0.4606 ± 0.0034** | **0.3329** | **0.8598** | **0.4800** |

---

## 6. Üç Üyenin En İyi Sonuçları (ÇD Macro-F1'e göre)

| Üye | Seçim yolu | Model | Öznitelik Kümesi | CV Macro-F1 | CV Bal. Acc | CV Accuracy | Test Macro-F1 | Test Accuracy |
|---|---|---|---|---|---|---|---|---|
| Mert Ali Kızılkaya | L1 (Lasso) | Soft Voting (RF + HistGB) | Tümü (Referans) (185) | 0.3854 ± 0.0027 | 0.4118 ± 0.0043 | 0.5353 ± 0.0011 | 0.3888 | 0.5379 |
| Halit Göymen | Mutual Information filtresi | k-NN (Ayarlı) | MI Filtre (92) | 0.3383 ± 0.0032 | 0.3566 ± 0.0030 | 0.4653 ± 0.0020 | 0.3353 | 0.4525 |
| Efe Yaman Sir | Gömülü ağaç önemi | HistGradientBoosting (Ayarli) | Tumu (Referans) (185) | 0.3311 ± 0.0016 | 0.4606 ± 0.0034 | 0.4275 ± 0.0021 | 0.3329 | 0.4289 |

Tam tablolar `results/` klasöründedir.
