# Endüstriyel Makine Anomali Tespiti (Autoencoder)

Bartın Üniversitesi Uygulamalı Quiz ödevi kapsamında geliştirilmiş, **Autoencoder** tabanlı endüstriyel makine anomali tespit projesi.

## Proje Dosyaları

| Dosya | Açıklama |
| :--- | :--- |
| `create_dataset.py` | Sentetik fabrika sensör veri setini üreten Python script'i |
| `factory_dataset.csv` | 1.500 normal + 150 anomalili (toplam 1.650 kayıt) veri seti |
| `train.py` | 3 farklı kayıp fonksiyonuyla Autoencoder modellerini eğiten, karşılaştıran ve en iyi modeli kaydeden script |
| `predict.py` | Kaydedilen modeli yükleyip 8 farklı doğrulama senaryosunu test eden tahmin script'i |
| `anomaly_model.keras` | En düşük doğrulama hatasına (`Val_MSE`) göre seçilen eğitilmiş model (`Model A (MSE)`) |
| `scaler.pkl` | Yalnızca eğitim verisine fit edilmiş `StandardScaler` nesnesi |
| `config.json` | Seçilen model, anomali eşiği, özellik listesi ve hiperparametre bilgileri |
| `results.csv` | 3 modelin karşılaştırmalı performans metrikleri tablosu |
| `loss_curves.png` | Eğitim ve doğrulama kayıp eğrileri grafiği |
| `confusion_matrices.png` | 3 modelin Confusion Matrix karşılaştırma grafiği |
| `README.md` | Proje dokümantasyonu ve kullanım rehberi |
| `AI_LOG.md` | Proje geliştirme sürecinde yapay zeka kullanım günlüğü |

## Kurulum

TensorFlow uyumluluğu için **Python 3.12** ortamı önerilir:

```bash
py -3.12 -m pip install "numpy<2.5" pandas scikit-learn tensorflow matplotlib seaborn joblib
```

## Çalıştırma Adımları

```bash
# 1. Veri setini oluştur
py -3.12 create_dataset.py

# 2. Modelleri eğit, karşılaştır ve en iyi modeli kaydet
py -3.12 train.py

# 3. Kaydedilen modelle 8 doğrulama senaryosunu çalıştır
py -3.12 predict.py
```

## Veri Seti Özeti

- **Toplam kayıt:** 1.650 (`Is_Anomaly = 0`: 1.500, `Is_Anomaly = 1`: 150)
- **Model girdisi olarak kullanılan 6 sensör sütunu:** `Temperature`, `Vibration`, `Pressure`, `Motor_RPM`, `Current`, `Working_Hours`
- **Model dışı bırakılan 5 sütun:** `Record_ID`, `Machine_ID`, `Is_Anomaly`, `Maintenance_Note`, `Archived_Task`
- **Anomali senaryoları (50'şer kayıt):**
  1. Aşırı ısınma ve yüksek motor akımı (`A-107` benzeri)
  2. Aşırı titreşim ve mekanik bağlantı gevşekliği (`A-101` benzeri)
  3. Basınç kaybı ve düşük motor devri (`A-104`)
- **Fabrika arşiv görevleri (`Archived_Task`):** `A-101` – `A-108` arası tüm kayıtlar temsil edilmektedir.

## Model Mimarisi ve Eğitim Parametreleri

- **Mimari:** `Input(6) -> Dense(64, relu) -> Dense(32, relu) -> Dense(16, relu) -> Bottleneck Dense(3, relu) -> Dense(16, relu) -> Dense(32, relu) -> Dense(64, relu) -> Output(6, linear)` (Toplam 6.217 parametre)
- **Optimizer:** `Adam (lr=0.001)`
- **Epoch / Batch size:** `20 / 32`
- **Veri bölünmesi:** Eğitim 1.050 normal (%70), Doğrulama 150 normal (%10), Test 450 (300 normal + 150 anomali)
- **Eşik yöntemi:** Doğrulama kümesi ortak yeniden oluşturma hatası (`MSE`) değerlerinin **95. yüzdeliği**

## Model Karşılaştırma Sonuçları

| Model | Loss | Accuracy | Precision | Recall | F1-Score | Test MSE | Test MAE | Val MSE | Threshold | Süre (sn) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A (MSE)** | MSE | 0.9622 | 0.8982 | **1.0000** | 0.9464 | **3.211571** | 1.055942 | **0.431962** | 1.079397 | 2.344 |
| **Model B (MAE)** | MAE | **0.9667** | **0.9141** | 0.9933 | **0.9521** | 3.352396 | **0.887431** | 0.500953 | 1.300733 | 2.272 |
| **Model C (Huber)** | Huber(δ=1.0) | 0.9622 | 0.8982 | **1.0000** | 0.9464 | 3.644567 | 1.070465 | 0.442210 | 1.082693 | 2.305 |

En düşük `Val_MSE` (`0.431962`) değerine sahip **Model A (MSE)** seçilerek `anomaly_model.keras` olarak kaydedilmiş ve yeniden yükleme sonrası tahminlerin `np.allclose` ile birebir eşleştiği (`max abs diff = 0.0000000000`) doğrulanmıştır.

## Değerlendirme Soruları ve Deney Sonuçlarına Dayalı Cevaplar

### 1. Autoencoder mimarisinde Bottleneck katmanının görevi nedir?
`6 → 64 → 32 → 16 → Bottleneck(3) → 16 → 32 → 64 → 6` mimarisindeki `Bottleneck Dense(3, relu)` katmanı, 6 boyutlu giriş sensör verisini **3 boyutlu gizli (latent) temsile** sıkıştırır. Bu bilgi darboğazı sayesinde ağ, girişleri birebir kopyalamak yerine **normal çalışma rejiminin temel örüntülerini ve sensörler arası korelasyonları** öğrenmeye zorlanır. Anomali içeren kayıtlar bu sıkıştırılmış normal uzayda doğru yeniden oluşturulamadığından yeniden oluşturma hatası (`MSE`) yükselir ve anomali tespit edilir.

### 2. MSE, MAE ve Huber Loss arasındaki fark nedir?
- **MSE (Mean Squared Error):** Hataların karesini alır. Büyük sapmaları karesel olarak cezalandırdığı için aykırı değerlere (outlier) karşı en hassas fonksiyondur; türevi her noktada pürüzsüzdür.
- **MAE (Mean Absolute Error):** Hataların mutlak değerini alır. Aykırı değerlere karşı MSE'ye göre daha dayanıklıdır (robust) ve hataları doğrusal cezalandırır; ancak sıfır noktasında türevi süreksizdir.
- **Huber Loss (`delta=1.0`):** Küçük hatalarda (`|error| ≤ delta`) **MSE** gibi karesel, büyük hatalarda (`|error| > delta`) **MAE** gibi doğrusal davranır. Böylece hem optimum civarında pürüzsüz yakınsama hem de aykırı değerlere karşı dayanıklılık sağlar.

### 3. Hangi kayıp fonksiyonu sizin deneyinizde daha başarılı olmuştur?
- **Model seçimi kriteri olan doğrulama hatasına (`Val_MSE`) göre:** **Model A (MSE)** en düşük `Val_MSE = 0.431962` ve en düşük `Test_MSE = 3.211571` değerleriyle en başarılı model olmuştur; ayrıca tüm 150 anomaliyi yakalayarak **`Recall = 1.0000`** elde etmiş (`Accuracy = 0.9622`, `F1 = 0.9464`) ve `anomaly_model.keras` olarak kaydedilmiştir.
- **Test sınıflandırma metrikleri ve `Test_MAE` açısından:** **Model B (MAE)** en yüksek `Accuracy (0.9667)`, `Precision (0.9141)`, `F1-Score (0.9521)` ve en düşük `Test_MAE (0.887431)` değerlerine ulaşmıştır (149/150 anomali yakalanmış, 14 yanlış alarm oluşmuştur).
- **Model C (Huber)** ise `Accuracy = 0.9622`, `Precision = 0.8982`, `Recall = 1.0000`, `F1 = 0.9464` ve `Val_MSE = 0.442210` ile MSE'ye çok yakın sonuç üretmiştir.

### 4. Üç modelin toplam iterasyon sayısı kaçtır?
Eğitim kümesinde **1.050** normal kayıt bulunmaktadır ve `batch_size = 32` kullanılmıştır:
- Bir epoch içindeki batch (iterasyon) sayısı: `ceil(1050 / 32) = 33` iterasyon (`32 × 32 = 1024`, kalan `26` kayıt için `+1` iterasyon).
- Bir model (`20` epoch) için: `20 × 33 = 660` iterasyon.
- **Üç modelin toplam iterasyon sayısı:** `3 × 660 = 1.980` iterasyon (toplam `60` epoch).

### 5. Veri setindeki hangi sütunlar model dışında bırakılmıştır? Neden?
Dışarıda bırakılan **5 sütun:** `Record_ID`, `Machine_ID`, `Is_Anomaly`, `Maintenance_Note`, `Archived_Task`.
- **`Is_Anomaly`:** Hedef etikettir; model denetimsiz (unsupervised) olarak yalnızca normal verilerden öğrenir. Girdi olarak kullanılması **veri sızıntısına (data leakage)** neden olur.
- **`Record_ID` ve `Machine_ID`:** Kimlik/indeks sütunlarıdır; fiziksel sensör bilgisi taşımaz ve modelin ezber yapmasına (overfitting) yol açar.
- **`Maintenance_Note` ve `Archived_Task`:** Serbest metin / kategorik bakım kayıtlarıdır; sayısal Dense Autoencoder girdisi için uygun değildir. `predict.py` Senaryo 8'de birebir aynı sensör değerlerine ama farklı `Maintenance_Note` ve `Archived_Task` kayıtlarına sahip iki makinenin **aynı sonucu** (`NORMAL`, `MSE = 0.02447045`) verdiği doğrulanmıştır.

### 6. Fabrika arşivindeki teknik gereksinimlerden hangileri mevcut projeye uygun değildir?
Mevcut sistem yalnızca **6 anlık sayısal sensör verisiyle** çalışan satır bazlı (tabular) denetimsiz bir Autoencoder olduğu için arşivdeki şu gereksinim/beklentiler bu projeye doğrudan uygun değildir:
- **Bakım notu ve arşiv metinlerinin (`Maintenance_Note`, `Archived_Task`) doğrudan modele dahil edilmesi:** Doğal dil işleme (NLP) veya ayrı bir metin/sınıflandırma modeli gerektirir.
- **Arıza türünü doğrudan sınıflandırma (ör. `A-101` titreşim vs. `A-107` aşırı ısınma vs. `A-104` basınç kaybı):** Autoencoder yalnızca *Normal / Anomali* ayrımı yapar; arıza sınıfı belirlemek için etiketli çok sınıflı (multi-class) bir model veya kök neden analiz katmanı gerekir.
- **Zaman serisi trend takibi ve ardışık geçmiş analizi:** Mevcut Dense katmanlar zamansal bağımlılık tutmaz; bunun için LSTM/1D-CNN tabanlı zaman serisi modelleri gerekir.
- **Fiziksel saha/bakım işlemleri** (sensör kalibrasyonu, yağlama, kayış/kaplin ayarı, fan temizliği gibi `A-101` – `A-108` kapsamındaki eylemler): Bunlar yazılım tahmininden sonra insan/CMMS tarafından yürütülen operasyonel adımlardır.

### 7. Anomali eşik değeri yükseltildiğinde sistemin davranışı nasıl değişir?
Karar kuralı `MSE > threshold → ANOMALİ` şeklindedir. Eşik değeri yükseltildiğinde sistem **daha seçici/tutucu** davranır:
- **Yanlış pozitif (False Positive / yanlış alarm) sayısı azalır**, buna bağlı olarak **Precision (Kesinlik) artar**.
- **Yanlış negatif (False Negative / kaçırılan anomali) sayısı artar**, buna bağlı olarak **Recall (Duyarlılık) düşer**.
- Deneyimizde `Model A (MSE)` için eşik %95 yüzdelikte (`1.079397`) iken 17 yanlış alarm ve 0 kaçırılan anomali (`Recall = 1.0000`) elde edilmiştir. Eşik daha da yükseltilirse yanlış alarmlar azalır ancak gerçek arızaları kaçırma riski artar.

