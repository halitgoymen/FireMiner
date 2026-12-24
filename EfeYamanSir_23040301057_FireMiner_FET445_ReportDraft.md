# FireMiner (FET445) — Final Raporu Taslağı (Efe Yaman Sir Bölümleri)

> **Not:** Bu belge, Mert Ali Kızılkaya'nın birleştireceği Word final raporu şablonuna (en fazla 15–20 sayfa, IEEE atıflı) doğrudan aktarılabilmesi için **Efe Yaman Sir (23040301057)** tarafından yürütülen veri tanıtımı, EDA/haritalar, gömülü öznitelik seçimi ve modelleme sonuçlarını eksiksiz biçimde sunar. Tüm rakamlar `EfeYamanSir_23040301057_FireMiner_FET445_1.ipynb` ve `EfeYamanSir_23040301057_FireMiner_FET445_2.ipynb` not defterlerinin çalıştırılmış çıktılarından (`results/efe_results.json`) alınmıştır.

---

## 1. Veri Setinin Tanıtımı ve Veri Sözlüğü

Bu çalışmada ABD Orman Servisi tarafından derlenen **Fire Program Analysis Fire-Occurrence Database (FPA FOD, 4. sürüm)** veri setinin Kaggle üzerindeki kamuya açık kopyası (*1.88 Million US Wildfires*, 1992–2015) kullanılmıştır [1], [2]. Veri seti **CC0: Public Domain** lisansıyla yayımlanmış olup kişisel veri içermez. Federal, eyalet ve yerel yangın teşkilatlarının 1992–2015 dönemindeki olay raporlama sistemlerinden birleştirilen veri setinde her bir satır, ABD sınırları içinde (50 eyalet, DC ve Porto Riko) coğrafi koordinatlı **tek bir orman yangını olayını** temsil eder.

Ham SQLite dosyası (`FPA_FOD_20170508.sqlite`, 795,79 MB) **1.880.465 satır ve 39 sütun** içerir. Hedef değişken olan `STAT_CAUSE_DESCR` 13 kategoriye sahiptir; ancak neden bilgisi taşımayan `Missing/Undefined` (166.723 kayıt, %8,87) eğitimden çıkarılmıştır. Geçersiz koordinat kontrolü (0 kayıt) ve tam tekrarlanan kayıtların temizlenmesi (14.248 kayıt) sonucunda **1.699.494 temiz kayıt ve 12 hedef sınıf** elde edilmiştir. Tüm ekip üyelerinin aynı veri üzerinde adil karşılaştırma yapabilmesi amacıyla sabit tohum (`random_state=42`) ile katmanlı **450.000 satırlık ortak örneklem** alınmış; bu örneklem yine sabit tohumla **%80 eğitim (360.000) / %20 kilitli test (90.000)** olarak bölünmüştür (`data/split_indices.npz`).

### Hedef Sızıntısı ve Dışarıda Bırakılan Sütunlar
Araştırma sorumuz yangının çıkış nedenini **yalnızca keşif anında bilinen bilgilerle** tahmin etmeyi amaçladığından, aşağıdaki sütun grupları kesinlikle dışarıda bırakılmıştır:
- **Hedef Sızıntısı (6 sütun):** `STAT_CAUSE_CODE` (hedefin sayısal kodu), `CONT_DATE`, `CONT_DOY`, `CONT_TIME` (söndürme zamanı), `FIRE_SIZE`, `FIRE_SIZE_CLASS` (son yanan alan).
- **Kimlik Numaraları (11 sütun):** `OBJECTID`, `FOD_ID`, `FPA_ID`, `LOCAL_FIRE_REPORT_ID`, `LOCAL_INCIDENT_ID`, `FIRE_CODE`, `ICS_209_INCIDENT_NUMBER`, `MTBS_ID`, `NWCG_REPORTING_UNIT_ID`, `SOURCE_REPORTING_UNIT`, `SOURCE_REPORTING_UNIT_NAME`.
- **Serbest Metin Olay Adları (4 sütun):** `FIRE_NAME`, `ICS_209_NAME`, `MTBS_FIRE_NAME`, `COMPLEX_NAME` (olay adı nedeni sızdırabilir).
- **Tekrarlayan / Teknik (4 sütun):** `OWNER_CODE`, `FIPS_CODE`, `FIPS_NAME`, `Shape`.

Modellemede kullanılan **13 ham öznitelik** ve durumsuz olarak türetilen **8 öznitelik** (`DISCOVERY_HOUR`, `DISCOVERY_TIME_MISSING`, `DOY_SIN`, `DOY_COS`, `DISCOVERY_MONTH`, `DISCOVERY_DOW`, `IS_WEEKEND`, `IS_JULY4_PERIOD`) tam 39 sütunluk veri sözlüğüyle birlikte Not Defteri 1'de sunulmuştur.

---

## 2. Keşifsel Veri Analizi (EDA) ve Görselleştirme

Veriyi değiştiren tüm kararlar **yalnızca eğitim kümesine (360.000 satır)** dayanır. Not Defteri 1'de üretilen 9 temel grafik (`figures/eda_01_...png` – `figures/eda_09_...png`) ve destekledikleri kararlar özetle şöyledir:

1. **Sınıf Dengesizliği (`figures/eda_01_class_balance.png`):** En büyük sınıf `Debris Burning` (%25,0) iken en küçük sınıf `Structure` (%0,22) olup sınıflar arasında ~113 kat dengesizlik bulunmaktadır (`Arson` %16,4). Bu bulgu, birincil ölçüt olarak **`Macro-F1`** ve modellerde **`class_weight='balanced'`** kullanımını destekler.
2. **Eksik Değer Analizi (`figures/eda_02_missing_values.png`):** 13 ham öznitelikten yalnızca `DISCOVERY_TIME` (eğitim kümesinde %44,9; ham veride %46,94) ve `COUNTY` (eğitim kümesinde %37,0; ham veride %36,06) eksik değer içerir. `DISCOVERY_TIME` eksikliği sınıflara göre %8,9 (`Fireworks`) ile %74,4 (`Railroad`) arasında büyük değişkenlik gösterdiğinden rastgele değildir (MNAR/MAR); bu nedenle **`DISCOVERY_TIME_MISSING`** ikili bayrağı türetilmiş, kategorik eksikler `"Bilinmiyor"` düzeyiyle doldurulmuştur.
3. **Sayısal Dağılımlar ve Aykırı Değerler (`figures/eda_03_numeric_distributions.png`):** Enlem/boylam uç değerleri Alaska, Hawaii ve Porto Riko'nun gerçek koordinatlarıdır; bu nedenle kırpma yapılmamış, sayısal eksiklerde medyan doldurma tercih edilmiştir.
4. **Coğrafi Yoğunluk ve Baskın Neden Haritası (`figures/eda_04_us_wildfire_density_map.png`):** Kıtasal ABD haritasında `Lightning` Batı ve Rocky Dağları'nda yoğunlaşırken `Debris Burning` ve `Arson` Güneydoğu ABD'de baskındır. Bu doğrusal olmayan mekânsal ayrışma ağaç ve topluluk modellerinin uygunluğunu destekler.
5. **Eyalet Hacmi ve Kundaklama Oranı (`figures/eda_05_state_and_arson_map.png`):** Kaliforniya, Georgia ve Teksas toplam hacimde liderken; Mississippi (%46,3), Tennessee (%37,6) ve Alabama (%31,7) gibi Güney eyaletlerinde `Arson` oranı %30'un üzerindedir. Bu bulgu bölgesel alt grup analizini gerekli kılar.
6. **Yıllık Trend, Mevsimsellik ve 4 Temmuz Etkisi (`figures/eda_06_temporal_seasonality.png`):** `Debris Burning` ilkbaharda, `Lightning` yazın zirve yaparken `Fireworks` neredeyse tamamen 4 Temmuz haftasında (DOY ~185) tepe oluşturur. Bu durum `DOY_SIN`, `DOY_COS`, `DISCOVERY_MONTH` ve `IS_JULY4_PERIOD` türetilimlerini destekler.
7. **Keşif Saati ve Haftanın Günü (`figures/eda_07_hour_and_dow.png`):** `Fireworks` ve `Arson` gece saatlerinde (20:00–03:00), `Lightning` öğleden sonra (14:00–18:00) artmakta; `Campfire` (%41,2) ve `Children` (%35,0) hafta sonlarında belirgin biçimde yükselmektedir (`DISCOVERY_HOUR`, `DISCOVERY_DOW`, `IS_WEEKEND`).
8. **Kurum ve Arazi Sahibi Isı Haritaları (`figures/eda_08_agency_owner_heatmap.png`):** Federal kurumlarda (`BLM` %60,4, `FS` %53,6, `NPS` %43,3 — yani %43–%60) `Lightning` baskınken, `TRIBE` (%51,0) ve `BIA` (%23,4) kayıtlarında `Arson`, özel arazilerde (`PRIVATE` %40,1) `Debris Burning` öne çıkar.
9. **Korelasyon ve Kardinalite (`figures/eda_09_correlation_redundancy.png`):** `DISCOVERY_DOY` ile `DOY_SIN` (r = -0,83) arasında beklenen yüksek negatif korelasyon ve `COUNTY`/`NWCG_REPORTING_UNIT_NAME` sütunlarında yüksek kardinalite gözlenmiştir; bu durum nadir düzeylerin fold içinde birleştirilmesini (`min_frequency=0.002`, `max_categories=40`) ve gömülü öznitelik seçimini destekler.

---

## 3. Öznitelik Mühendisliği ve Bireysel Öznitelik Seçimi (Efe Yaman Sir)

- **Ortak Ön İşleme (`src/common.py`):** Sayısal sütunlar medyanla doldurulup (doğrusal modelde `StandardScaler` ile ölçeklenerek), kategorik sütunlar `"Bilinmiyor"` ile doldurulup fold içinde `OneHotEncoder(min_frequency=0.002, max_categories=40)` ile kodlanır. Ortak referans kümesi toplam **185 kodlanmış öznitelik** üretir.
- **Bireysel Öznitelik Seçim Yolu — Gömülü Ağaç Tabanlı Seçim (`SelectFromModel` + `ExtraTreesClassifier`):** Tek değişkenli filtrelerin (ANOVA F / $\chi^2$) yakalayamadığı konum × mevsim × kurum etkileşimlerini korumak amacıyla, her çapraz doğrulama katmanının içinde (`scikit-learn Pipeline`) `ExtraTreesClassifier(class_weight='balanced_subsample')` ile `threshold='median'` tabanlı gömülü seçim uygulanmıştır. Bu yöntem öznitelik sayısını **185'ten 92–93'e (%50 azalma)** indirmiş; konum (`LATITUDE`, `LONGITUDE`), zamansal döngü (`DISCOVERY_DOY`, `DOY_COS`, `DOY_SIN`, `FIRE_YEAR`), keşif saati/eksiklik bayrağı (`DISCOVERY_HOUR`, `DISCOVERY_TIME_MISSING`) ve kurum/arazi sahibi göstergelerini en yüksek önemle korumuştur (`figures/mod_01_feature_importance.png`).

---

## 4. Ortak Değerlendirme Protokolü ve Modelleme Karşılaştırma Tablosu

Tüm modeller aynı 5-katlı katmanlı çapraz doğrulama (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) ile değerlendirilmiş, hiperparametreler yalnızca eğitim kümesinde `RandomizedSearchCV` ile ayarlanmış ve kilitli test kümesi (90.000 satır) en sonda **yalnızca bir kez** kullanılmıştır.

| Aile | Model | Öznitelik Alt Kümesi | CV Macro-F1 (Birincil) | CV Bal. Acc | CV Accuracy | CV ROC-AUC (OvR) | CV Arson Recall | Train Macro-F1 | Test Macro-F1 | Test Bal. Acc | Test Accuracy | Test ROC-AUC | Test Arson Rec | Süre (sn/kat) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Kukla | DummyClassifier (`most_frequent`) | Tümü (185) | 0.0335 ± 0.0000 | 0.0833 ± 0.0000 | 0.2514 ± 0.0000 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0335 | 0.0335 | 0.0833 | 0.2514 | 0.5000 | 0.0000 | 5.4 |
| Temel | DecisionTree (Ayarlı) | Tümü (185) | 0.2816 ± 0.0021 | 0.3949 ± 0.0082 | 0.3617 ± 0.0018 | 0.7610 ± 0.0056 | 0.4037 ± 0.0117 | 0.3779 | 0.2840 | 0.3927 | 0.3643 | 0.7640 | 0.4060 | 23.2 |
| Temel | DecisionTree (Ayarlı) | Gömülü Ağaç (92) | 0.2804 ± 0.0014 | 0.3922 ± 0.0058 | 0.3594 ± 0.0024 | 0.7605 ± 0.0036 | 0.3960 ± 0.0069 | 0.3784 | 0.2831 | 0.3968 | 0.3615 | 0.7629 | 0.4041 | 25.0 |
| Temel | LogisticRegression (`C=2.0`) | Tümü (185) | 0.2680 ± 0.0015 | 0.4035 ± 0.0054 | 0.3473 ± 0.0019 | 0.8190 ± 0.0017 | 0.3554 ± 0.0032 | 0.2700 | 0.2664 | 0.4044 | 0.3438 | 0.8194 | 0.3557 | 23.0 |
| Temel | LogisticRegression (`C=2.0`) | Gömülü Ağaç (92) | 0.2516 ± 0.0018 | 0.3859 ± 0.0053 | 0.3270 ± 0.0029 | 0.8069 ± 0.0018 | 0.2995 ± 0.0108 | 0.2526 | 0.2482 | 0.3821 | 0.3231 | 0.8068 | 0.2952 | 28.5 |
| Topluluk | RandomForest (Ayarlı) | Tümü (185) | 0.3075 ± 0.0014 | 0.4322 ± 0.0036 | 0.4056 ± 0.0011 | 0.8351 ± 0.0021 | 0.4001 ± 0.0021 | 0.3369 | 0.3078 | 0.4378 | 0.4036 | 0.8370 | 0.3964 | 13.9 |
| Topluluk | RandomForest (Ayarlı) | Gömülü Ağaç (92) | 0.3130 ± 0.0016 | 0.4320 ± 0.0037 | 0.4131 ± 0.0026 | 0.8373 ± 0.0016 | 0.4217 ± 0.0071 | 0.3537 | 0.3139 | 0.4397 | 0.4112 | 0.8386 | 0.4064 | 17.8 |
| Topluluk | **HistGradientBoosting (Ayarlı)** | **Tümü (185)** | **0.3311 ± 0.0016*** | **0.4606 ± 0.0034*** | **0.4275 ± 0.0021*** | **0.8554 ± 0.0011*** | **0.4714 ± 0.0047*** | 0.3643 | **0.3329** | **0.4650** | **0.4289** | **0.8598** | **0.4800** | 43.3 |
| Topluluk | HistGradientBoosting (Ayarlı) | Gömülü Ağaç (92) | 0.3302 ± 0.0019 | 0.4597 ± 0.0043 | 0.4266 ± 0.0032 | 0.8539 ± 0.0008 | 0.4693 ± 0.0042 | 0.3647 | 0.3310 | 0.4635 | 0.4265 | 0.8567 | 0.4756 | 45.6 |

*En iyi hiperparametreler (eğitim kümesinde seçilmiştir):*
- `DecisionTree`: `max_depth=24, min_samples_leaf=15, max_features=None`
- `LogisticRegression`: `C=2.0, solver='lbfgs'`
- `RandomForest`: `n_estimators=120, max_depth=16, min_samples_leaf=5, max_features='sqrt'`
- `HistGradientBoosting`: `learning_rate=0.15, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=5.0`

### Karşılaştırma Yorumu
1. **Kukla modele göre kazanç:** En iyi model olan ayarlı `HistGradientBoosting` (Tümü, 185 öznitelik), çoğunluk sınıfı kukla modeline göre birincil ölçüt olan `Macro-F1`'de **~10 kat artış** (`0.0335 → 0.3311` ÇD, `0.3329` test), `ROC-AUC`'de `0.5000 → 0.8598` ve `Arson Recall`'da `%0 → %48,0` kazanç sağlamıştır; tüm farklar katmanlar arası standart sapmanın (`±0.0016`) çok üzerindedir.
2. **Aşırı öğrenme farkı:** Tek başına `DecisionTree` eğitim ve ÇD `Macro-F1` skorları arasında `0.096` aşırı öğrenme farkı (`0.3779` vs `0.2816`) gösterirken, topluluk modelleri (`RandomForest`: `0.041`, `HistGradientBoosting`: `0.033`) bu farkı üçte bire indirerek çok daha güçlü genelleme sağlamıştır. `LogisticRegression` neredeyse sıfır aşırı öğrenme (`0.001`) gösterse de doğrusal sınırları nedeniyle düşük kapasite (yüksek yanlılık) sergilemiştir.
3. **Gömülü öznitelik seçiminin etkisi:** Öznitelik sayısını yarıya indiren (`185 → 92`) gömülü ağaç seçimi, `RandomForest`'ta `Macro-F1` skorunu `0.3075 → 0.3130` (+0.0055, standart sapmanın >3 katı) artırarak gürültülü seyrek sütunları elemenin faydasını göstermiş; `HistGradientBoosting` ve `DecisionTree`'de skoru neredeyse tamamen korumuştur (`-0.0009` ve `-0.0012`). Buna karşılık doğrusal `LogisticRegression` nadir one-hot göstergelerinden fayda gördüğünden 185 öznitelikte daha yüksek performans (`0.2680` vs `0.2516`) vermiştir.

---

## 5. Hata Analizi, Alt Grup Performansı, İşe Yaramayan Denemeler ve Sınırlılıklar

- **Sınıf bazlı başarı ve tipik hatalar (`figures/mod_02_confusion_matrix.png`, `figures/mod_03_per_class_f1.png`):** En iyi model `Lightning` (`F1=0.738`, `Recall=%69,2`), `Arson` (`F1=0.502`, `Recall=%48,0`) ve `Debris Burning` (`F1=0.446`) sınıflarında güçlüdür; `Fireworks` sınıfında 4 Temmuz özniteliği sayesinde `%76,2` duyarlılık yakalanmıştır. Buna karşılık çok nadir sınıflar (`Structure` %0,22 → `F1=0.060`, `Powerline` → `F1=0.121`) yüksek duyarlılık (`%46–%60`) elde etse de düşük kesinlik (precision) nedeniyle F1'de geride kalmakta; heterojen bir grup olan `Miscellaneous` diğer insan kaynaklı nedenlerle sıkça karışmaktadır.
- **Bölgesel ve arazi sahibi alt grup analizi (`figures/mod_04_subgroup_performance.png`):** Test kümesinde doğruluk Batı'da (`%51,3`) ve federal arazilerde (`BLM %70,5`, `USFS %66,6`) en yüksektir (yıldırım kaynaklı yangınların belirgin imzası nedeniyle). Buna karşılık `Arson Recall` Güney'de `%58,6` ve Ortabatı'da `%47,7` iken Kuzeydoğu'da `%8,5` ve Batı'da `%15,3` düzeyinde kalmaktadır; bu durum operasyonel kullanımlarda bölgesel eşik kalibrasyonu gereğine işaret eder.
- **Sınırlı kalan hedefler ve işe yaramayan denemeler:**
  1. Proje Önerisi'nde hedeflenen `Macro-F1 ≥ 0.30` eşiği topluluk modelleriyle rahatlıkla aşılmış (`0.3329`), ancak `Accuracy ≥ 0.50` hedefi `0.4289` düzeyinde kalmıştır. Bunun temel nedeni `class_weight='balanced'` stratejisinin azınlık sınıflarının duyarlılığını artırmak uğruna büyük sınıfların (`Debris Burning`, `Miscellaneous`) kesinliğinden ödün vermesidir.
  2. Doğrusal `LogisticRegression` modelinde `saga` çözücüsü 360.000 satır ve 12 sınıfta yakınsama açısından aşırı yavaş kalmış, `lbfgs` çözücüsüne geçilerek hız sorunu çözülmüştür; ancak doğrusal model yine de ağaç/topluluk modellerinin gerisinde kalmıştır.
- **Verinin sınırlılıkları:** `DISCOVERY_TIME` (%46,9) ve `COUNTY` (%36,1) sütunlarındaki yüksek eksiklik, `Miscellaneous` sınıfının kurumdan kuruma değişen etiketleme alışkanlıkları ve hava durumu/rüzgâr/bitki örtüsü gibi meteorolojik değişkenlerin veri setinde bulunmaması, yalnızca keşif anı meta verileriyle ulaşılabilecek doğruluk tavanını doğal olarak sınırlandırmaktadır.

---

## 6. Katkı Beyanı — Efe Yaman Sir (23040301057)

- Ham 39 sütunlu veri sözlüğünün hazırlanması, hedef sızıntısı kontrolleri ve ortak veri hazırlık/sabit bölme altyapısının (`src/prepare_data.py`, `src/common.py`) kurulması.
- Yalnızca eğitim kümesine dayalı kapsamlı keşifsel veri analizi (EDA) ve kıtasal ABD coğrafi yoğunluk/baskın neden haritaları dahil 9 adet görselleştirmenin üretilmesi (`EfeYamanSir_23040301057_FireMiner_FET445_1.ipynb`).
- Bireysel öznitelik seçim yolu olarak CV içinde gömülü ağaç tabanlı öznitelik seçiminin (`SelectFromModel` + `ExtraTreesClassifier`) uygulanması; kukla, 2 temel (`DecisionTree`, `LogisticRegression`) ve 2 topluluk (`RandomForest`, `HistGradientBoosting`) modelinin hiperparametre ayarı, 5-katlı ÇD, tek seferlik test değerlendirmesi, hata/karışıklık matrisi ve bölgesel/arazi sahibi alt grup analizlerinin gerçekleştirilmesi (`EfeYamanSir_23040301057_FireMiner_FET445_2.ipynb`).

---

## Kaynakça (IEEE)

- [1] K. C. Short, "Spatial wildfire occurrence data for the United States, 1992–2015 [FPA_FOD_20170508]," 4. sürüm, Forest Service Research Data Archive, Fort Collins, CO, ABD, 2017. Erişim: https://doi.org/10.2737/RDS-2013-0009.4
- [2] R. Tatman, "1.88 Million US Wildfires," Kaggle. Erişim: https://www.kaggle.com/datasets/rtatman/188-million-us-wildfires
- [3] J. K. Balch, B. A. Bradley, J. T. Abatzoglou, R. C. Nagy, E. J. Fusco ve A. L. Mahood, "Human-started wildfires expand the fire niche across the United States," *Proc. Natl. Acad. Sci. USA*, cilt 114, sayı 11, ss. 2946–2951, 2017.
