# FireMiner (FET445) — Final Raporu Taslağı (Mert Ali Kızılkaya Bölümleri)

> Final raporunda birleştirilmek üzere hazırlanmıştır. Sayılar `MertAliKizilkaya_23040301051_FireMiner_FET445_1.ipynb` çıktılarından alınmıştır (`results/mert_model_comparison.csv`, `results/mert_results.json`).

## 1. Öznitelik Seçimi: L1 (Lasso)

L1 cezası, lojistik regresyonda işe az yarayan katsayıları tam olarak sıfır yapar. Bütün öznitelikler aynı modelde birlikte değerlendirildiği için, aynı bilgiyi taşıyan sütunlardan biri elenebilir. Seçim `SelectFromModel` ile `Pipeline` içindedir ve her katta yalnızca eğitim kısmından öğrenilir. Hesap süresi nedeniyle L1 modeli, katın eğitim kısmından alınan 40.000 satırlık katmanlı alt örneklemde ve her sınıf için ayrı kurulur (`liblinear`, `C = 0,01`).

185 özniteliğin 73'ünün katsayısı 12 sınıfın hepsinde sıfır olmuş, kalanların en güçlü 92'si tutulmuştur (`figures/mert_01_l1_secimi.png`). 92 sayısı, filtre ve gömülü ağaç seçimiyle eşit öznitelikte karşılaştırma için seçilmiştir. Üç yöntem 67 öznitelikte birleşir; L1 ile ağaç seçimi 77, L1 ile MI filtresi 75 ortak öznitelik tutar.

## 2. Sınıf Dengesizliği: Ağırlığın Gücü

En büyük sınıf en küçüğün yaklaşık 113 katıdır. Sınıf ağırlığı `(n / (K · n_c)) ^ α` biçiminde ayarlanmıştır; `α = 1`, `class_weight='balanced'` ile aynıdır. 3 katlı iç çapraz doğrulamada (ÇD) üç modelin Macro-F1 ortalaması `α = 0,5`'te en yüksektir (`figures/mert_02_sinif_agirligi.png`). Random Forest'ta `α = 1` yerine `α = 0,5` kullanmak Macro-F1'i 0,302'den 0,339'a, accuracy'yi 0,400'den 0,499'a çıkarmış, balanced accuracy'yi 0,421'den 0,355'e indirmiştir. Ağırlıksız duruma (`α = 0`) göre tam dengeleme Random Forest'ta Macro-F1'i artırır (0,291 → 0,302), Lojistik Regresyon'da (0,276 → 0,265) ve Karar Ağacı'nda (0,297 → 0,254) azaltır.

## 3. Modeller

| Aile | Model | Seçilen ayarlar |
|---|---|---|
| Kukla | `DummyClassifier` | `most_frequent` |
| Temel | `LogisticRegression` | `C=1.0` |
| Temel | `DecisionTreeClassifier` | `max_depth=24`, `min_samples_leaf=100` |
| Topluluk | `RandomForestClassifier` | `max_depth=24`, `min_samples_leaf=5`, `max_features=0.3`, `max_samples=0.5`, 150 ağaç |
| Topluluk | `HistGradientBoostingClassifier` | `learning_rate=0.2`, `max_leaf_nodes=63`, `min_samples_leaf=50`, `l2_regularization=1.0` |
| Topluluk | Soft Voting | Random Forest + HistGradientBoosting, eşit ağırlık |

Ayarlar eğitim kümesinden alınan 120.000 satırlık örneklemde, 3 katlı iç ÇD ve Macro-F1 ile seçilmiştir. Kukla dışındaki bütün modellerde `α = 0,5` kullanılmıştır.

## 4. Karşılaştırma Tablosu

5 katlı ÇD ortalaması ± standart sapma; test kümesi 90.000 satır. Kalın değerler ilgili sütunun en iyisidir.

| Model | Öznitelikler | ÇD Macro-F1 | ÇD Bal. Acc | ÇD Accuracy | ÇD ROC-AUC | ÇD Arson Rec | Eğitim Macro-F1 | Test Macro-F1 | Test Bal. Acc | Test Accuracy | Test ROC-AUC | Test Arson Rec | Süre (sn/kat) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DummyClassifier (most_frequent) | Tümü (Referans) (185) | 0,0335 ± 0,0000 | 0,0833 ± 0,0000 | 0,2514 ± 0,0000 | 0,5000 ± 0,0000 | 0,0000 ± 0,0000 | 0,0335 | 0,0335 | 0,0833 | 0,2514 | 0,5000 | 0,0000 | 2,1 |
| LogisticRegression (Ayarlı) | Tümü (Referans) (185) | 0,3099 ± 0,0017 | 0,3471 ± 0,0017 | 0,4606 ± 0,0025 | 0,8298 ± 0,0018 | 0,3903 ± 0,0045 | 0,3131 | 0,3124 | 0,3509 | 0,4623 | 0,8302 | 0,3908 | 35,8 |
| LogisticRegression (Ayarlı) | L1 (Lasso) (92) | 0,3008 ± 0,0020 | 0,3360 ± 0,0034 | 0,4524 ± 0,0016 | 0,8218 ± 0,0018 | 0,3565 ± 0,0052 | 0,3028 | 0,3024 | 0,3365 | 0,4518 | 0,8214 | 0,3587 | 31,2 |
| DecisionTree (Ayarlı) | Tümü (Referans) (185) | 0,3426 ± 0,0026 | 0,3886 ± 0,0024 | 0,4880 ± 0,0018 | 0,8280 ± 0,0043 | 0,4860 ± 0,0086 | 0,3695 | 0,3467 | 0,3941 | 0,4919 | 0,8310 | 0,4876 | 10,7 |
| DecisionTree (Ayarlı) | L1 (Lasso) (92) | 0,3429 ± 0,0026 | 0,3890 ± 0,0028 | 0,4878 ± 0,0023 | 0,8279 ± 0,0040 | 0,4826 ± 0,0069 | 0,3698 | 0,3465 | 0,3945 | 0,4913 | 0,8315 | 0,4848 | 9,9 |
| RandomForest (Ayarlı) | Tümü (Referans) (185) | 0,3799 ± 0,0028 | 0,4056 ± 0,0035 | 0,5325 ± 0,0013 | 0,8649 ± 0,0019 | 0,5153 ± 0,0025 | 0,5754 | 0,3861 | 0,4133 | 0,5342 | 0,8687 | 0,5211 | 34,3 |
| RandomForest (Ayarlı) | L1 (Lasso) (92) | 0,3798 ± 0,0027 | 0,4066 ± 0,0026 | 0,5321 ± 0,0017 | 0,8649 ± 0,0022 | 0,5154 ± 0,0031 | 0,5727 | 0,3839 | 0,4115 | 0,5333 | 0,8683 | 0,5209 | 23,4 |
| HistGradientBoosting (Ayarlı) | Tümü (Referans) (185) | 0,3790 ± 0,0016 | 0,4079 ± 0,0023 | 0,5262 ± 0,0015 | 0,8653 ± 0,0011 | 0,5189 ± 0,0052 | 0,5063 | 0,3822 | 0,4103 | 0,5296 | 0,8709 | 0,5265 | 63,4 |
| HistGradientBoosting (Ayarlı) | L1 (Lasso) (92) | 0,3774 ± 0,0025 | 0,4054 ± 0,0028 | 0,5262 ± 0,0023 | 0,8643 ± 0,0010 | 0,5213 ± 0,0035 | 0,5112 | 0,3801 | 0,4115 | 0,5260 | 0,8690 | 0,5267 | 49,3 |
| Soft Voting (RF + HistGB) | Tümü (Referans) (185) | **0,3854 ± 0,0027** | **0,4118 ± 0,0043** | 0,5353 ± 0,0011 | **0,8703 ± 0,0016** | 0,5241 ± 0,0021 | 0,5497 | **0,3888** | 0,4146 | **0,5379** | **0,8748** | **0,5332** | 149,4 |
| Soft Voting (RF + HistGB) | L1 (Lasso) (92) | 0,3841 ± 0,0027 | 0,4103 ± 0,0022 | **0,5357 ± 0,0024** | 0,8700 ± 0,0014 | **0,5271 ± 0,0038** | 0,5519 | **0,3888** | **0,4177** | 0,5355 | 0,8740 | 0,5314 | 91,7 |

Grafik: `figures/mert_03_model_karsilastirma.png`

## 5. Yorum

- **En iyi model.** Soft Voting + bütün öznitelikler: Macro-F1 0,3854 (ÇD) ve 0,3888 (test), accuracy 0,5379 (test). Kukla modelde bu değerler 0,0335 ve 0,2514'tür. Proje Önerisi'ndeki iki hedef de (Macro-F1 ≥ 0,30, accuracy ≥ 0,50) aşılmıştır.
- **Ekip içindeki yeri.** ÇD Macro-F1'e göre üç üyenin sonuçları arasında ilk sıradadır. Kazancın ana kaynağı L1 seçimi değil, yarı güçte sınıf ağırlığıdır: aynı model (HistGradientBoosting), aynı 185 öznitelik ve aynı katlarda `α = 1` ile 0,3350 (Halit Göymen), `α = 0,5` ile 0,3790 elde edilmiştir. Hiperparametreler de biraz farklıdır.
- **Bedeli.** Balanced accuracy 0,41'dir; tam dengeli HistGradientBoosting modellerinde 0,46'dır. Nadir nedenleri kaçırmamak öncelikliyse tam dengeli modeller daha uygundur.
- **L1 seçiminin etkisi.** Karar Ağacı ve Random Forest'ta fark yoktur (+0,0003 ve 0,0000). HistGradientBoosting'de -0,0016, oylamada -0,0013, Lojistik Regresyon'da -0,0091'dir. Topluluklarda eğitim süresi kısalır. L1 skoru yükseltmez, ancak özniteliklerin yarısını neredeyse bedelsiz eler.
- **Aşırı öğrenme.** Eğitim ile ÇD arasındaki fark Lojistik Regresyon'da 0,003, Karar Ağacı'nda 0,027, HistGradientBoosting'de 0,127, oylamada 0,164, Random Forest'ta 0,196'dır.

## 6. En İyi Modelin Öznitelik Önemleri

Permütasyon önemine göre (`figures/mert_05_oznitelik_onemi.png`) en önemli iki grup koordinat (karıştırılınca Macro-F1'de 0,111 düşüş) ve mevsim/tarihtir (0,097). Bunları kaynak sistem (0,054), raporlayan kurum (0,050) ve yıl (0,041) izler. İlçe neredeyse katkı vermez (0,004). Kaynak sistem ve kurumun öne çıkması, modelin bir ölçüde kurumların etiketleme alışkanlığını öğrenmiş olabileceğini düşündürür.

## 7. Hata Analizi, İşe Yaramayan Denemeler ve Sınırlılıklar

- Model `Lightning` (F1 0,78), `Debris Burning` (0,59) ve `Arson` (0,54) sınıflarında güçlü, `Smoking` ve `Structure` (0,09) sınıflarında zayıftır (`figures/mert_04_hata_analizi.png`).
- Belirsiz kayıtlar en büyük sınıf olan `Debris Burning`'e kayar: `Smoking` ve `Children` kayıtlarının %32'si, `Arson` kayıtlarının %23'ü.
- `Campfire` kayıtlarının %22'si `Lightning` sanılır. İkisi de Batı'da (%57 ve %76; genelde %31) ve federal kayıtlarda (%54 ve %73; genelde %28) yoğundur. Mevsim ortak değildir: yaz payı `Lightning`'de %79, `Campfire`'da %36'dır (genelde %33).
- `Arson` duyarlılığı Güney'de 0,61, Kuzeydoğu'da 0,29, Batı'da 0,26'dır.
- **Zaman sınırlılığı.** Ortak bölme rastgele ve katmanlıdır; eğitim ve test aynı yılları içerir. Eğitim kümesinin içinde yapılan ek denemede Random Forest 1992–2011 kayıtlarıyla eğitilip 2012–2015 kayıtlarında ölçüldüğünde Macro-F1 0,279, accuracy 0,468 çıktı; aynı büyüklükte rastgele bölmede bu değerler 0,382 ve 0,529'dur. Buradaki skorlar bu yüzden gelecek yıllara aynen taşınamaz.
- **Lojistik Regresyon yineleme sınırı.** Bütün özniteliklerle eğitilen model, kontrol edilen ilk ÇD katında 300 yineleme sınırında durdu; yakınsama uyarıları not defterinde gizlenmiştir. Aynı katta sınır yükseltilince model 315 yinelemede yakınsadı ve Macro-F1 0,3108'den 0,3112'ye çıktı. L1 kümesiyle model 274 yinelemede kendiliğinden yakınsar. Etki, sonuçları değiştirmeyecek kadar küçüktür.
- Yukarıdaki iki ek denemenin kodu not defterinde yer almaz.
- Çok sınıflı `saga` çözücüsü L1 ile makul sürede yakınsamadı. Oylamaya Lojistik Regresyon veya Karar Ağacı eklemek skoru düşürdü.
- Bazı en iyi ayarlar arama aralığının ucundadır; daha geniş bir arama skoru biraz artırabilir.

## 8. Katkı — Mert Ali Kızılkaya (23040301051)

- L1 tabanlı öznitelik seçimi, ceza gücü ve seçim kararlılığı analizi, üç seçim yönteminin karşılaştırılması.
- Sınıf ağırlığının gücünün incelenmesi.
- Kukla, Lojistik Regresyon, Karar Ağacı, Random Forest, HistGradientBoosting ve Soft Voting modellerinin ayarlanması, 5 katlı ÇD ve test değerlendirmesi.
- En iyi modelin hata analizi ve öznitelik önemleri.
