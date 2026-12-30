# AI Kullanım Günlüğü (AI_LOG.md)

Bu dosya, **Bartın Üniversitesi Uygulamalı Quiz** ödevi (`Autoencoder-Quiz-25019921051`) kapsamında yapay zeka asistanından alınan destekleri ve yapılan teknik doğrulamaları özetler.

## 1. Ortam Kurulumu ve Kütüphane Kontrolü
- **İşlem:** Sistemde yüklü Python sürümleri (`3.15.3` ve `3.12.10`) kontrol edildi.
- **Karar:** TensorFlow uyumluluğu nedeniyle **Python 3.12.10** ortamı seçildi ve `numpy`, `pandas`, `scikit-learn`, `tensorflow`, `matplotlib`, `seaborn`, `joblib` paketleri kuruldu.
- **Karşılaşılan Sorun ve Çözüm:** `numpy 2.6.0` sürümü ile `tensorflow 2.22.1` arasında `np.issubdtype` kaynaklı uyumluluk hatası oluştu; `numpy` sürümü `2.4.6` olarak güncellenerek sorun giderildi.

## 2. Sentetik Veri Seti Üretimi (`create_dataset.py` → `factory_dataset.csv`)
- **İşlem:** 1.500 normal ve 150 anomalili (3 arıza senaryosu × 50 kayıt) toplam 1.650 kayıt üreten script oluşturuldu ve çalıştırıldı.
- **Doğrulama:** Normal sensör aralıkları, sınıf dağılımları, senaryo sayıları ve `A-101` – `A-108` arası `Archived_Task` temsili kontrol edildi.

## 3. Model Eğitimi ve Karşılaştırma (`train.py`)
- **İşlem:** Sadece 6 sensör sütunu (`Temperature`, `Vibration`, `Pressure`, `Motor_RPM`, `Current`, `Working_Hours`) kullanılarak `%70/%10/%20` normal veri bölünmesi yapıldı; 150 anomali yalnızca test kümesine eklendi.
- **Model Mimarisi:** `6 → 64 → 32 → 16 → 3 → 16 → 32 → 64 → 6` (6.217 parametre), aynı başlangıç ağırlıklarıyla `MSE`, `MAE` ve `Huber(delta=1.0)` kayıp fonksiyonları karşılaştırıldı.
- **Çıktılar:** `results.csv`, `loss_curves.png`, `confusion_matrices.png`, `anomaly_model.keras`, `scaler.pkl`, `config.json`.
- **Doğrulama:** En düşük `Val_MSE` değerine göre **Model A (MSE)** seçildi (`Val_MSE = 0.431962`, `Threshold = 1.079397`). Kaydetme öncesi ve yeniden yükleme sonrası tahminler `np.allclose` ile doğrulandı (`True`, maksimum fark `0.0000000000`).

## 4. Sistem Doğrulama Testleri (`predict.py`)
- **İşlem:** Kaydedilen model, scaler ve config yüklenerek 8 doğrulama senaryosu (normal, aşırı sıcaklık, yüksek titreşim, negatif `Motor_RPM`, eksik sensör, metin girişi, tüm değerler sıfır, aynı sensör verileriyle farklı `Maintenance_Note`/`Archived_Task`) çalıştırıldı.
- **Doğrulama:** Geçersiz girişlerde kontrollü hata mesajları döndüğü ve metin/arşiv sütunlarının tahmin sonucunu değiştirmediği (`True`) doğrulandı.

## 5. Yapay Zekâ Kodlarında Yapılan Düzenlemeler ve İyileştirmeler
- `create_dataset.py`: İlk taslakta yer alan ancak kullanılmayan `NORMAL_TASKS` sabiti temizlendi; tüm arşiv görevlerinin (`A-101` – `A-108`) veri setinde temsil edilmesi için olasılık dağılımı ayarlandı. Türkçe karakterlerin Excel'de düzgün açılması için `utf-8-sig` kodlaması kullanıldı.
- `train.py`: Arayüzsüz terminal ortamında grafik kaydının hatasız çalışması için `matplotlib.use("Agg")` eklendi. Üç modelin aynı başlangıç ağırlıklarıyla eğitilmesini garanti altına almak amacıyla `initial_weights = base_model.get_weights()` ve her model öncesi `set_weights(initial_weights)` yapısı kuruldu.
- `predict.py`: Negatif `Motor_RPM`, eksik alan, metin girişi ve tüm değerlerin sıfır olması senaryolarına ek olarak `boolean` tip, sonlu olmayan (`NaN`/`inf`) değer ve diğer negatif sensör değerlerine karşı da kontrollü hata yakalama eklendi.
- `AI_LOG.md` ve `README.md`: Eksik dokümantasyon dosyaları proje çıktılarıyla birebir örtüşecek şekilde oluşturuldu ve GitHub senkronizasyonu sonrasında güncellendi.

## 6. Karşılaşılan Sorunlar ve Çözümleri
1. **Python sürüm uyumsuzluğu:** Sistemde varsayılan Python `3.15.3` olduğu için TensorFlow kurulumu ve çalışması adına `py -3.12` (Python `3.12.10`) ortamı tercih edildi.
2. **NumPy – TensorFlow uyumsuzluğu:** `numpy 2.6.0` ile `tensorflow 2.22.1` arasında `AttributeError: 'builtin_function_or_method' object has no attribute '_tf_api_names'` (`np.issubdtype`) hatası alındı; `numpy` sürümü `2.4.6` olarak düşürülerek (`numpy<2.5`) çözüldü.
3. **Git'in PATH'te bulunmaması ve uzak depo çakışması:** Git `C:\Program Files\Git\cmd\git.exe` yolundan doğrudan çağrıldı. Uzak repoda GitHub'ın otomatik oluşturduğu tek satırlık `README.md` bulunduğu için ilk push reddedildi; `git merge --allow-unrelated-histories -s ours origin/main` ile force-push gerekmeden güvenli birleştirme yapılıp `main` dalına yüklendi.

## 7. Dokümantasyon ve Sürüm Kontrolü
- **İşlem:** Tüm zorunlu 12 dosyanın varlığı doğrulandı, `README.md` ve `AI_LOG.md` tamamlandı ve `https://github.com/Semina0606/Autoencoder-Quiz-25019921051` deposuna push edildi.
