# FireMiner (FET445) — Final Raporu Taslağı (Halit Göymen Bölümleri)

> Mert Ali'nin birleştireceği Word raporu için hazırlanmıştır. Sayılar `HalitGoymen_23040301091_FireMiner_FET445_1.ipynb` çıktılarından alınmıştır (`results/halit_model_comparison.csv`, `results/halit_results.json`).

## 1. Öznitelik Seçimi: Filtre (`SelectKBest` + Mutual Information)

Ortak ön işleme 185 kodlanmış öznitelik üretir. Mutual Information (MI), her özniteliğin yangın nedeni hakkında ne kadar bilgi taşıdığını modelden bağımsız olarak puanlar. ANOVA F yalnızca sınıf ortalamalarını karşılaştırdığı için, enlem, boylam ve yılın günü gibi doğrusal olmayan ilişkilerde MI tercih edilmiştir. Seçim `Pipeline` içindedir ve her katta yalnızca eğitim kısmından öğrenilir. Hesap maliyeti nedeniyle puanlar 40.000 satırlık katmanlı alt örneklemde hesaplanır.

En yüksek puanlı öznitelikler `LONGITUDE`, yılın günü (`DOY_SIN`, `DISCOVERY_DOY`, `DOY_COS`) ve `LATITUDE`'dir (`figures/halit_01_mi_secimi.png`).

**Öznitelik sayısı.** 3 katlı iç çapraz doğrulamada (ÇD) en yüksek Macro-F1 185 özniteliğin tamamıyla elde edilmiştir (0,3263). `k = 92` ile kayıp 0,0023'tür. Seçimin etkisini ölçmek ve gömülü ağaç seçimiyle eşit sayıda öznitelikte karşılaştırmak için `k = 92` kullanılmıştır.

## 2. Modeller

| Aile | Model | Seçilen ayarlar |
|---|---|---|
| Kukla | `DummyClassifier` | `most_frequent` |
| Temel | k-NN | `n_neighbors=35`, `weights='distance'`, sınıf başına en fazla 20.000 satır |
| Temel | `GaussianNB` | `var_smoothing=0.01`, eşit sınıf önselleri |
| Topluluk | `ExtraTreesClassifier` | `max_depth=24`, `min_samples_leaf=3`, `max_features='sqrt'`, 150 ağaç |
| Topluluk | `HistGradientBoostingClassifier` | `learning_rate=0.15`, `max_leaf_nodes=63`, `min_samples_leaf=50`, `l2_regularization=5.0` |

k-NN'de `class_weight` seçeneği olmadığından sınıf dengesizliği, Proje Önerisi'nde planlandığı gibi kat içinde alt örneklemeyle ele alınmıştır. Ayarlar eğitim kümesinde 3 katlı iç ÇD ile, Macro-F1'e göre seçilmiştir.

## 3. Karşılaştırma Tablosu

5 katlı ÇD ortalaması ± standart sapma; test kümesi 90.000 satır. Kalın değerler ilgili sütunun en iyisidir.

| Model | Öznitelikler | ÇD Macro-F1 | ÇD Bal. Acc | ÇD Accuracy | ÇD ROC-AUC | ÇD Arson Rec | Eğitim Macro-F1 | Test Macro-F1 | Test Bal. Acc | Test Accuracy | Test ROC-AUC | Test Arson Rec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DummyClassifier (most_frequent) | Tümü (Referans) (185) | 0,0335 ± 0,0000 | 0,0833 ± 0,0000 | 0,2514 ± 0,0000 | 0,5000 ± 0,0000 | 0,0000 ± 0,0000 | 0,0335 | 0,0335 | 0,0833 | 0,2514 | 0,5000 | 0,0000 |
| k-NN (Ayarlı) | Tümü (Referans) (185) | 0,3289 ± 0,0026 | 0,3475 ± 0,0022 | 0,4523 ± 0,0018 | 0,8083 ± 0,0017 | 0,4589 ± 0,0033 | 0,8027 | 0,3251 | 0,3548 | 0,4369 | 0,8134 | 0,4342 |
| k-NN (Ayarlı) | MI Filtre (92) | **0,3383 ± 0,0032** | 0,3566 ± 0,0030 | **0,4653 ± 0,0020** | 0,8126 ± 0,0025 | **0,4850 ± 0,0050** | 0,8066 | 0,3353 | 0,3642 | **0,4525** | 0,8203 | 0,4643 |
| GaussianNB (Ayarlı) | Tümü (Referans) (185) | 0,2073 ± 0,0027 | 0,3444 ± 0,0050 | 0,2987 ± 0,0040 | 0,7745 ± 0,0022 | 0,2232 ± 0,0091 | 0,2079 | 0,2060 | 0,3388 | 0,2990 | 0,7744 | 0,2199 |
| GaussianNB (Ayarlı) | MI Filtre (92) | 0,2036 ± 0,0019 | 0,3304 ± 0,0018 | 0,3052 ± 0,0045 | 0,7611 ± 0,0031 | 0,1898 ± 0,0060 | 0,2038 | 0,1999 | 0,3247 | 0,2980 | 0,7622 | 0,1782 |
| ExtraTrees (Ayarlı) | Tümü (Referans) (185) | 0,3134 ± 0,0019 | 0,4369 ± 0,0030 | 0,4135 ± 0,0024 | 0,8401 ± 0,0021 | 0,4045 ± 0,0037 | 0,4184 | 0,3148 | 0,4461 | 0,4129 | 0,8433 | 0,4034 |
| ExtraTrees (Ayarlı) | MI Filtre (92) | 0,3157 ± 0,0019 | 0,4386 ± 0,0042 | 0,4166 ± 0,0019 | 0,8417 ± 0,0020 | 0,4093 ± 0,0025 | 0,4242 | 0,3168 | 0,4459 | 0,4176 | 0,8439 | 0,4107 |
| HistGradientBoosting (Ayarlı) | Tümü (Referans) (185) | 0,3350 ± 0,0022 | **0,4616 ± 0,0039** | 0,4325 ± 0,0023 | **0,8572 ± 0,0009** | 0,4764 ± 0,0033 | 0,3773 | **0,3379** | **0,4677** | 0,4354 | **0,8610** | **0,4801** |
| HistGradientBoosting (Ayarlı) | MI Filtre (92) | 0,3332 ± 0,0006 | 0,4575 ± 0,0039 | 0,4316 ± 0,0016 | 0,8555 ± 0,0015 | 0,4750 ± 0,0051 | 0,3758 | 0,3312 | 0,4608 | 0,4275 | 0,8578 | 0,4723 |

Grafik: `figures/halit_02_model_karsilastirma.png`

## 4. Yorum

- **En iyi model.** ÇD Macro-F1'e göre k-NN + MI Filtre ilk sıradadır, ancak HistGradientBoosting ile farkı (0,003) katlar arası sapma kadardır ve testte sıra değişir. İki model Macro-F1'de fiilen eşittir.
- **Hata yapısı farklıdır.** k-NN büyük sınıflarda daha doğrudur (ÇD accuracy 0,465'e karşı 0,433). HistGradientBoosting nadir sınıfları daha çok yakalar (balanced accuracy 0,462'ye karşı 0,357).
- **MI filtresinin etkisi modele bağlıdır.** k-NN'de +0,0095, ExtraTrees'te +0,0023 artış; HistGradientBoosting'de -0,0018, GaussianNB'de -0,0037 kayıp görülmüştür. En çok k-NN'in yararlanması beklenen bir sonuçtur, çünkü bilgi taşımayan sütunlar uzaklığı bozar.
- **Gömülü ağaç seçimiyle karşılaştırma.** İki yöntemin tuttuğu 92 öznitelikten 75'i ortaktır. MI filtresi hafta sonu bayrağını ve haftanın günü sütunlarının hepsini eler, gömülü seçim tutar. HistGradientBoosting'de iki yöntemin de kaybı küçüktür (gömülü: -0,0009, MI: -0,0018).

## 5. Hata Analizi ve Sınırlılıklar

- k-NN + MI Filtre testte en iyi `Lightning` sınıfını tanır (F1 0,72). `Structure` (duyarlılık 0,02) ve `Smoking` (0,07) neredeyse hiç yakalanamaz. `Debris Burning` ile `Arson` sık karışır (`figures/halit_03_hata_analizi.png`).
- `Arson` duyarlılığı Güney'de 0,55, Batı'da 0,19, Kuzeydoğu'da 0,17'dir.
- Macro-F1 ≥ 0,30 hedefi aşılmıştır. Accuracy ≥ 0,50 hedefine ulaşılamamıştır (en yüksek test değeri 0,4525).
- k-NN, ExtraTrees ve HistGradientBoosting'de bazı en iyi ayarlar arama aralığının ucundadır; daha geniş bir arama skoru biraz artırabilir.
- Not defteri geliştirilirken test değerlendirmesi birden fazla kez çalıştırılmıştır; seçimler test skoruna göre değil, eğitim kümesindeki ÇD'ye göre yapılmıştır.

## 6. Katkı — Halit Göymen (23040301091)

- Filtre tabanlı öznitelik seçimi (`SelectKBest` + Mutual Information) ve öznitelik sayısı analizi.
- Kukla, k-NN, GaussianNB, ExtraTrees ve HistGradientBoosting modellerinin ayarlanması, 5 katlı ÇD ve test değerlendirmesi.
- Sınıf ve bölge bazında hata analizi, gömülü ağaç seçimiyle karşılaştırma.
