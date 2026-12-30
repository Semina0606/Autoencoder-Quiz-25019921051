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
