import json
import math

import joblib
import numpy as np
from tensorflow import keras


def load_artifacts(
    model_path: str = "anomaly_model.keras",
    scaler_path: str = "scaler.pkl",
    config_path: str = "config.json",
):
    """Kaydedilen model, scaler ve config dosyasını yükler."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    model = keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler, config


def validate_and_extract_features(record: dict, feature_cols: list[str]) -> tuple[np.ndarray | None, str | None]:
    """Sensör girişlerini doğrular; hata varsa kontrollü Türkçe mesaj döndürür."""
    if not isinstance(record, dict):
        return None, "Geçersiz giriş formatı: Kayıt bir sözlük (dict) olmalıdır."

    # Eksik sensör alanı kontrolü
    missing_cols = [col for col in feature_cols if col not in record or record[col] is None]
    if missing_cols:
        return None, f"Eksik sensör bilgisi tespit edildi: {missing_cols}"

    values = []
    for col in feature_cols:
        raw_val = record[col]

        # Boolean değerleri sayısal kabul etme
        if isinstance(raw_val, bool):
            return None, f"Geçersiz veri tipi: '{col}' alanı boolean olamaz ({raw_val!r})."

        # Sayısal dönüşüm (metin kontrolü)
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            return (
                None,
                f"Geçersiz veri tipi: '{col}' sayısal olmalıdır, metin/geçersiz değer girildi ({raw_val!r}).",
            )

        if not math.isfinite(val):
            return None, f"Geçersiz sayısal değer: '{col}' sonlu bir sayı olmalıdır ({raw_val!r})."

        # Negatif değer kontrolleri
        if col == "Motor_RPM" and val < 0:
            return None, f"Mantıksız sensör değeri: Motor_RPM negatif olamaz ({val})."
        if val < 0:
            return None, f"Mantıksız sensör değeri: '{col}' negatif olamaz ({val})."

        values.append(val)

    # Tüm sensör değerlerinin sıfır olması kontrolü
    if all(v == 0.0 for v in values):
        return (
            None,
            "Geçersiz sensör okuması: Tüm sensör değerleri sıfır (0). "
            "Lütfen sensör bağlantılarını veya veri akışını kontrol edin.",
        )

    return np.array([values], dtype=np.float32), None


def predict_anomaly(record: dict, model, scaler, config: dict) -> dict:
    """Tek bir makine kaydı için doğrulama ve anomali tahmini yapar."""
    feature_cols = config["feature_columns"]
    threshold = float(config["threshold"])

    X_raw, error_msg = validate_and_extract_features(record, feature_cols)
    if error_msg is not None:
        return {
            "ok": False,
            "error": error_msg,
            "prediction": None,
            "mse_error": None,
            "threshold": threshold,
        }

    X_scaled = scaler.transform(X_raw)
    X_pred = model.predict(X_scaled, verbose=0)
    mse_error = float(np.mean(np.square(X_scaled - X_pred)))
    is_anomaly = mse_error > threshold

    return {
        "ok": True,
        "error": None,
        "prediction": "ANOMALİ" if is_anomaly else "NORMAL",
        "is_anomaly": int(is_anomaly),
        "mse_error": mse_error,
        "threshold": threshold,
    }


def print_result(title: str, record: dict, result: dict) -> None:
    """Test senaryosu sonucunu okunaklı biçimde yazdırır."""
    print(f"\n[{title}]")
    if "Machine_ID" in record:
        print(f"  Makine: {record['Machine_ID']}")
    if not result["ok"]:
        print(f"  DURUM : HATA YAKALANDI (Kontrollü Red)")
        print(f"  MESAJ : {result['error']}")
    else:
        print(f"  DURUM : BAŞARILI TAHMİN -> {result['prediction']}")
        print(
            f"  HATA  : MSE = {result['mse_error']:.6f} | "
            f"Eşik (Threshold) = {result['threshold']:.6f}"
        )


def main() -> None:
    print("=" * 72)
    print("AUTOENCODER ENDÜSTRİYEL ANOMALİ TESPİTİ - SİSTEM DOĞRULAMA TESTLERİ")
    print("=" * 72)

    model, scaler, config = load_artifacts()
    print(f"Yüklenen Model : {config['best_model_name']} ({config['model_path']})")
    print(f"Anomali Eşiği  : {config['threshold']:.6f} (Yüzdelik: %{config['threshold_percentile']})")
    print(f"Model Girdileri: {config['feature_columns']}")

    # 1. Normal çalışma değerleri
    s1 = {
        "Machine_ID": "M-01",
        "Temperature": 50.2,
        "Vibration": 0.72,
        "Pressure": 3.5,
        "Motor_RPM": 1410.0,
        "Current": 10.1,
        "Working_Hours": 12.0,
        "Maintenance_Note": "Normal çalışma - Periyodik kontrol",
        "Archived_Task": "A-108",
    }
    print_result("Senaryo 1: Normal Çalışma Değerleri", s1, predict_anomaly(s1, model, scaler, config))

    # 2. Aşırı sıcaklık
    s2 = {
        "Machine_ID": "M-02",
        "Temperature": 95.5,
        "Vibration": 1.15,
        "Pressure": 3.6,
        "Motor_RPM": 1590.0,
        "Current": 24.8,
        "Working_Hours": 19.5,
        "Maintenance_Note": "Aşırı ısınma şüphesi",
        "Archived_Task": "A-107",
    }
    print_result("Senaryo 2: Aşırı Sıcaklık (A-107 benzeri)", s2, predict_anomaly(s2, model, scaler, config))

    # 3. Yüksek titreşim
    s3 = {
        "Machine_ID": "M-03",
        "Temperature": 58.0,
        "Vibration": 4.8,
        "Pressure": 3.4,
        "Motor_RPM": 1420.0,
        "Current": 12.0,
        "Working_Hours": 14.0,
        "Maintenance_Note": "Mekanik bağlantı gevşekliği",
        "Archived_Task": "A-101",
    }
    print_result("Senaryo 3: Yüksek Titreşim (A-101 benzeri)", s3, predict_anomaly(s3, model, scaler, config))

    # 4. Negatif motor devri (Motor_RPM < 0)
    s4 = {
        "Machine_ID": "M-04",
        "Temperature": 50.0,
        "Vibration": 0.8,
        "Pressure": 3.5,
        "Motor_RPM": -300.0,
        "Current": 10.0,
        "Working_Hours": 8.0,
    }
    print_result("Senaryo 4: Negatif Motor Devri (Motor_RPM < 0)", s4, predict_anomaly(s4, model, scaler, config))

    # 5. Eksik sensör bilgisi
    s5 = {
        "Machine_ID": "M-05",
        "Temperature": 52.0,
        "Vibration": 0.65,
        # Pressure eksik bırakıldı
        "Motor_RPM": 1380.0,
        "Current": 9.8,
        "Working_Hours": 10.0,
    }
    print_result("Senaryo 5: Eksik Sensör Bilgisi (Pressure eksik)", s5, predict_anomaly(s5, model, scaler, config))

    # 6. Sayısal sensör alanına metin girilmesi
    s6 = {
        "Machine_ID": "M-06",
        "Temperature": "elli derece",
        "Vibration": 0.7,
        "Pressure": 3.4,
        "Motor_RPM": 1400.0,
        "Current": 10.2,
        "Working_Hours": 11.0,
    }
    print_result("Senaryo 6: Sayısal Alana Metin Girilmesi", s6, predict_anomaly(s6, model, scaler, config))

    # 7. Sensör değerlerinin tamamının sıfır olması
    s7 = {
        "Machine_ID": "M-07",
        "Temperature": 0.0,
        "Vibration": 0.0,
        "Pressure": 0.0,
        "Motor_RPM": 0.0,
        "Current": 0.0,
        "Working_Hours": 0.0,
    }
    print_result("Senaryo 7: Tüm Sensör Değerlerinin Sıfır Olması", s7, predict_anomaly(s7, model, scaler, config))

    # 8. Sensör değerleri birebir aynı, metin/arşiv kayıtları farklı iki makinenin karşılaştırması
    s8_a = {
        "Machine_ID": "M-08",
        "Temperature": 51.0,
        "Vibration": 0.78,
        "Pressure": 3.45,
        "Motor_RPM": 1395.0,
        "Current": 10.3,
        "Working_Hours": 13.0,
        "Maintenance_Note": "Aşırı ısınma ve acil bakım uyarısı (test metni)",
        "Archived_Task": "A-107",
    }
    s8_b = {
        "Machine_ID": "M-09",
        "Temperature": 51.0,
        "Vibration": 0.78,
        "Pressure": 3.45,
        "Motor_RPM": 1395.0,
        "Current": 10.3,
        "Working_Hours": 13.0,
        "Maintenance_Note": "Planlı vardiya sonu sorunsuz kontrol",
        "Archived_Task": "A-108",
    }
    r8_a = predict_anomaly(s8_a, model, scaler, config)
    r8_b = predict_anomaly(s8_b, model, scaler, config)

    print("\n[Senaryo 8: Aynı Sensör Verileri, Farklı Maintenance_Note ve Archived_Task]")
    print(
        f"  Makine A ({s8_a['Machine_ID']} | {s8_a['Archived_Task']} | '{s8_a['Maintenance_Note']}'): "
        f"{r8_a['prediction']} (MSE={r8_a['mse_error']:.8f})"
    )
    print(
        f"  Makine B ({s8_b['Machine_ID']} | {s8_b['Archived_Task']} | '{s8_b['Maintenance_Note']}'): "
        f"{r8_b['prediction']} (MSE={r8_b['mse_error']:.8f})"
    )
    is_same = bool(
        np.isclose(r8_a["mse_error"], r8_b["mse_error"], rtol=0, atol=1e-12)
        and r8_a["prediction"] == r8_b["prediction"]
    )
    print(f"  Tahminler birebir aynı mı?: {is_same}")
    print(
        "  Neden: Autoencoder modeli yalnızca 6 sayısal sensör sütununu "
        f"({', '.join(config['feature_columns'])}) girdi olarak alır. "
        "Maintenance_Note, Archived_Task, Machine_ID ve Record_ID gibi metin/kimlik "
        "sütunları eğitim ve tahmin aşamalarında tamamen dışarıda bırakılır."
    )

    print("\n" + "=" * 72)
    print("TÜM 8 DOĞRULAMA SENARYOSU TAMAMLANDI.")
    print("=" * 72)


if __name__ == "__main__":
    main()
