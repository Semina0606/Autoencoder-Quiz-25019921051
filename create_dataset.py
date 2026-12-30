import numpy as np
import pandas as pd

# Tekrarlanabilirlik için sabit tohum (seed)
SEED = 42
rng = np.random.default_rng(SEED)

# Fabrika arşiv kayıtları (A-101 .. A-108)
ARCHIVED_TASKS = {
    "A-101": "Mekanik bağlantı gevşekliği ve rulman/titreşim kontrolü",
    "A-102": "Periyodik yağlama ve dişli kutusu genel bakımı",
    "A-103": "Sensör kalibrasyonu ve kontrol panosu doğrulaması",
    "A-104": "Pnömatik/hidrolik hat basınç kaçağı ve devir kontrolü",
    "A-105": "Kayış gerginliği ve kaplin hizalama ayarı",
    "A-106": "Soğutma fanı ve hava filtresi temizliği",
    "A-107": "Aşırı ısınma ve yüksek motor akımı termal incelemesi",
    "A-108": "Planlı vardiya sonu genel performans testi",
}

MACHINE_IDS = [f"M-{i:02d}" for i in range(1, 11)]


def clipped_normal(mean: float, std: float, low: float, high: float, size: int) -> np.ndarray:
    """Belirtilen aralıkta kırpılmış normal dağılım üretir."""
    return np.clip(rng.normal(loc=mean, scale=std, size=size), low, high)


def generate_normal_records(n: int = 1500) -> pd.DataFrame:
    """Normal çalışma aralıklarında 1.500 kayıt üretir."""
    # Hafif korelasyonlu gerçekçi normal sensör verileri
    working_hours = np.round(clipped_normal(12.5, 5.5, 1.0, 24.0, n), 1)
    load_factor = (working_hours - 12.5) / 23.0  # -0.5 ile +0.5 arası

    temperature = np.round(
        np.clip(rng.normal(50.0, 5.5, n) + load_factor * 6.0, 35.0, 65.0), 2
    )
    vibration = np.round(
        np.clip(rng.normal(0.75, 0.25, n) + np.abs(load_factor) * 0.12, 0.1, 1.5), 3
    )
    pressure = np.round(
        np.clip(rng.normal(3.5, 0.55, n), 2.0, 5.0), 2
    )
    motor_rpm = np.round(
        np.clip(rng.normal(1400.0, 140.0, n) + load_factor * 60.0, 1000.0, 1800.0), 1
    )
    current = np.round(
        np.clip(rng.normal(10.0, 1.8, n) + (motor_rpm - 1400.0) / 300.0, 5.0, 15.0), 2
    )

    # Normal kayıtları arşivdeki rutin bakım görevlerine dağıt (tüm kodların temsili için)
    all_normal_pool = list(ARCHIVED_TASKS.keys())
    task_probs = [0.06, 0.18, 0.18, 0.08, 0.18, 0.12, 0.06, 0.14]
    archived_task = rng.choice(all_normal_pool, size=n, p=task_probs)
    maintenance_note = [
        f"Normal çalışma - {ARCHIVED_TASKS[t]}" for t in archived_task
    ]

    return pd.DataFrame(
        {
            "Machine_ID": rng.choice(MACHINE_IDS, size=n),
            "Temperature": temperature,
            "Vibration": vibration,
            "Pressure": pressure,
            "Motor_RPM": motor_rpm,
            "Current": current,
            "Working_Hours": working_hours,
            "Is_Anomaly": 0,
            "Maintenance_Note": maintenance_note,
            "Archived_Task": archived_task,
        }
    )


def generate_anomaly_records() -> pd.DataFrame:
    """3 farklı arıza senaryosu için 50'şer adet toplam 150 anomalili kayıt üretir."""
    # Senaryo 1: Aşırı ısınma ve yüksek motor akımı (A-107 benzeri)
    n1 = 50
    s1 = pd.DataFrame(
        {
            "Machine_ID": rng.choice(MACHINE_IDS, size=n1),
            "Temperature": np.round(clipped_normal(88.0, 7.5, 72.0, 110.0, n1), 2),
            "Vibration": np.round(clipped_normal(1.15, 0.25, 0.6, 1.8, n1), 3),
            "Pressure": np.round(clipped_normal(3.6, 0.5, 2.3, 4.9, n1), 2),
            "Motor_RPM": np.round(clipped_normal(1580.0, 120.0, 1250.0, 1850.0, n1), 1),
            "Current": np.round(clipped_normal(23.5, 2.8, 18.0, 30.0, n1), 2),
            "Working_Hours": np.round(clipped_normal(18.0, 3.5, 10.0, 24.0, n1), 1),
            "Is_Anomaly": 1,
            "Maintenance_Note": "Aşırı ısınma ve yüksek motor akımı tespit edildi (A-107 benzeri arıza)",
            "Archived_Task": "A-107",
        }
    )

    # Senaryo 2: Aşırı titreşim / mekanik bağlantı sorunu (A-101 benzeri)
    n2 = 50
    s2 = pd.DataFrame(
        {
            "Machine_ID": rng.choice(MACHINE_IDS, size=n2),
            "Temperature": np.round(clipped_normal(59.0, 6.0, 46.0, 72.0, n2), 2),
            "Vibration": np.round(clipped_normal(4.2, 0.85, 2.5, 6.5, n2), 3),
            "Pressure": np.round(clipped_normal(3.4, 0.5, 2.1, 4.8, n2), 2),
            "Motor_RPM": np.round(clipped_normal(1430.0, 150.0, 1050.0, 1780.0, n2), 1),
            "Current": np.round(clipped_normal(12.2, 2.0, 7.5, 16.5, n2), 2),
            "Working_Hours": np.round(clipped_normal(14.0, 5.0, 3.0, 24.0, n2), 1),
            "Is_Anomaly": 1,
            "Maintenance_Note": "Aşırı titreşim ve mekanik bağlantı gevşekliği tespit edildi (A-101 benzeri arıza)",
            "Archived_Task": "A-101",
        }
    )

    # Senaryo 3: Basınç kaybı ve düşük motor devri
    n3 = 50
    s3 = pd.DataFrame(
        {
            "Machine_ID": rng.choice(MACHINE_IDS, size=n3),
            "Temperature": np.round(clipped_normal(47.0, 5.5, 35.0, 62.0, n3), 2),
            "Vibration": np.round(clipped_normal(0.95, 0.3, 0.3, 1.8, n3), 3),
            "Pressure": np.round(clipped_normal(0.85, 0.28, 0.2, 1.5, n3), 2),
            "Motor_RPM": np.round(clipped_normal(670.0, 105.0, 400.0, 880.0, n3), 1),
            "Current": np.round(clipped_normal(7.2, 1.4, 4.0, 11.0, n3), 2),
            "Working_Hours": np.round(clipped_normal(12.0, 5.5, 1.0, 24.0, n3), 1),
            "Is_Anomaly": 1,
            "Maintenance_Note": "Basınç kaybı ve düşük motor devri tespit edildi (hat/valf kontrolü gerekli)",
            "Archived_Task": "A-104",
        }
    )

    return pd.concat([s1, s2, s3], ignore_index=True)


def main() -> None:
    normal_df = generate_normal_records(1500)
    anomaly_df = generate_anomaly_records()

    df = pd.concat([normal_df, anomaly_df], ignore_index=True)
    # Kayıtları rastgele karıştır ve Record_ID ata
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    df.insert(0, "Record_ID", [f"REC-{i:04d}" for i in range(1, len(df) + 1)])

    output_path = "factory_dataset.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Veri seti '{output_path}' olarak kaydedildi.")
    print(f"Toplam kayıt sayısı: {len(df)}")
    print("\nSınıf dağılımı (Is_Anomaly):")
    print(df["Is_Anomaly"].value_counts().sort_index().to_string())
    print("\nAnomali senaryo dağılımı:")
    print(df[df["Is_Anomaly"] == 1]["Maintenance_Note"].value_counts().to_string())
    print("\nArchived_Task dağılımı:")
    print(df["Archived_Task"].value_counts().sort_index().to_string())
    print("\nNormal kayıt istatistikleri:")
    feature_cols = ["Temperature", "Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours"]
    print(df[df["Is_Anomaly"] == 0][feature_cols].describe().loc[["min", "mean", "max"]].round(2).to_string())


if __name__ == "__main__":
    main()
