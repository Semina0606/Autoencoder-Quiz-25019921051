import json
import os
import random
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

# Tekrarlanabilirlik ayarları
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Sütun tanımları
FEATURE_COLS = [
    "Temperature",
    "Vibration",
    "Pressure",
    "Motor_RPM",
    "Current",
    "Working_Hours",
]
EXCLUDED_COLS = [
    "Record_ID",
    "Machine_ID",
    "Is_Anomaly",
    "Maintenance_Note",
    "Archived_Task",
]

# Eğitim hiperparametreleri
LEARNING_RATE = 0.001
EPOCHS = 20
BATCH_SIZE = 32
THRESHOLD_PERCENTILE = 95


def build_autoencoder(input_dim: int = 6) -> keras.Model:
    """Belirtilen simetrik Autoencoder mimarisini oluşturur."""
    inputs = keras.Input(shape=(input_dim,), name="sensor_input")
    x = layers.Dense(64, activation="relu", name="encoder_dense_1")(inputs)
    x = layers.Dense(32, activation="relu", name="encoder_dense_2")(x)
    x = layers.Dense(16, activation="relu", name="encoder_dense_3")(x)
    bottleneck = layers.Dense(3, activation="relu", name="bottleneck")(x)
    x = layers.Dense(16, activation="relu", name="decoder_dense_1")(bottleneck)
    x = layers.Dense(32, activation="relu", name="decoder_dense_2")(x)
    x = layers.Dense(64, activation="relu", name="decoder_dense_3")(x)
    outputs = layers.Dense(input_dim, activation="linear", name="sensor_output")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="Autoencoder")


def plot_loss_curves(histories: dict, output_path: str = "loss_curves.png") -> None:
    """Üç modelin eğitim ve doğrulama kayıp eğrilerini çizer ve kaydeder."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle("Autoencoder Eğitim ve Doğrulama Kayıp Eğrileri", fontsize=14, fontweight="bold")

    for ax, (model_name, history) in zip(axes, histories.items()):
        epochs_range = range(1, len(history.history["loss"]) + 1)
        ax.plot(epochs_range, history.history["loss"], label="Eğitim Kaybı", linewidth=2)
        ax.plot(
            epochs_range,
            history.history["val_loss"],
            label="Doğrulama Kaybı",
            linewidth=2,
            linestyle="--",
        )
        ax.set_title(model_name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrices(
    confusion_matrices: dict, output_path: str = "confusion_matrices.png"
) -> None:
    """Üç modelin Confusion Matrix grafiklerini çizer ve kaydeder."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle("Autoencoder Confusion Matrix Karşılaştırması", fontsize=14, fontweight="bold")

    labels = ["Normal (0)", "Anomali (1)"]
    for ax, (model_name, cm) in zip(axes, confusion_matrices.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
            annot_kws={"size": 12, "fontweight": "bold"},
        )
        ax.set_title(model_name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Tahmin Edilen")
        ax.set_ylabel("Gerçek")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    # 1. Veri setini oku ve kullanılmayan sütunları ayır
    df = pd.read_csv("factory_dataset.csv")
    print("=" * 70)
    print("1. VERİ SETİ YÜKLEME VE SÜTUN SEÇİMİ")
    print("=" * 70)
    print(f"Toplam kayıt sayısı: {len(df)}")
    print(f"Model girdisi olarak kullanılan sensör sütunları ({len(FEATURE_COLS)}): {FEATURE_COLS}")
    print(f"Dışarıda bırakılan sütunlar ({len(EXCLUDED_COLS)}): {EXCLUDED_COLS}")

    # 2. Normal kayıtları %70 eğitim, %10 doğrulama, %20 test olarak böl
    normal_df = df[df["Is_Anomaly"] == 0].reset_index(drop=True)
    anomaly_df = df[df["Is_Anomaly"] == 1].reset_index(drop=True)

    train_normal_df, temp_normal_df = train_test_split(
        normal_df, test_size=0.30, random_state=SEED, shuffle=True
    )
    val_normal_df, test_normal_df = train_test_split(
        temp_normal_df, test_size=2.0 / 3.0, random_state=SEED, shuffle=True
    )

    # Anomalili kayıtları SADECE test kümesine ekle
    test_df = (
        pd.concat([test_normal_df, anomaly_df], ignore_index=True)
        .sample(frac=1.0, random_state=SEED)
        .reset_index(drop=True)
    )

    X_train_raw = train_normal_df[FEATURE_COLS].values
    X_val_raw = val_normal_df[FEATURE_COLS].values
    X_test_raw = test_df[FEATURE_COLS].values
    y_test = test_df["Is_Anomaly"].values

    print("\nVeri bölünmesi:")
    print(f"  Eğitim kümesi (yalnızca normal):    {len(X_train_raw)} kayıt")
    print(f"  Doğrulama kümesi (yalnızca normal): {len(X_val_raw)} kayıt")
    print(
        f"  Test kümesi:                        {len(X_test_raw)} kayıt "
        f"({int(np.sum(y_test == 0))} normal + {int(np.sum(y_test == 1))} anomali)"
    )

    # 3. StandardScaler ile SADECE eğitim verisine fit ederek ölçeklendir
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)
    X_test = scaler.transform(X_test_raw)

    print("\nÖlçeklendirme sonrası eğitim dizisi boyutları:")
    print(f"  Eğitim girdi (X_train) boyutu: {X_train.shape}")
    print(f"  Eğitim hedef (y_train) boyutu: {X_train.shape}")

    # 4. Autoencoder mimarisini oluştur ve özetini yazdır
    print("\n" + "=" * 70)
    print("2. AUTOENCODER MİMARİSİ")
    print("=" * 70)
    base_model = build_autoencoder(input_dim=len(FEATURE_COLS))
    base_model.summary()
    initial_weights = base_model.get_weights()

    # 5. Aynı başlangıç ağırlıklarıyla 3 bağımsız model eğit
    print("\n" + "=" * 70)
    print("3. MODELLERİN EĞİTİMİ")
    print("=" * 70)
    model_configs = [
        ("Model A (MSE)", keras.losses.MeanSquaredError(), "MSE"),
        ("Model B (MAE)", keras.losses.MeanAbsoluteError(), "MAE"),
        ("Model C (Huber)", keras.losses.Huber(delta=1.0), "Huber(delta=1.0)"),
    ]

    trained_models = {}
    histories = {}
    confusion_matrices = {}
    results = []
    test_predictions_cache = {}

    for model_name, loss_fn, loss_label in model_configs:
        print(f"\n>>> {model_name} eğitiliyor (loss={loss_label})...")
        tf.keras.utils.set_random_seed(SEED)
        model = build_autoencoder(input_dim=len(FEATURE_COLS))
        model.set_weights(initial_weights)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
            loss=loss_fn,
        )

        start_time = time.perf_counter()
        history = model.fit(
            X_train,
            X_train,
            validation_data=(X_val, X_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            verbose=0,
        )
        train_time = time.perf_counter() - start_time
        print(
            f"    Tamamlandı | Süre: {train_time:.2f} sn | "
            f"Son Train Loss: {history.history['loss'][-1]:.6f} | "
            f"Son Val Loss: {history.history['val_loss'][-1]:.6f}"
        )

        # 6. Doğrulama hatalarını ortak yöntemle (MSE) hesapla ve %95 eşik belirle
        X_val_pred = model.predict(X_val, verbose=0)
        val_mse_errors = np.mean(np.square(X_val - X_val_pred), axis=1)
        val_mse = float(np.mean(val_mse_errors))
        threshold = float(np.percentile(val_mse_errors, THRESHOLD_PERCENTILE))

        # Test kümesinde tahmin yap (test verisi eşik/eğitim için kullanılmadı)
        X_test_pred = model.predict(X_test, verbose=0)
        test_mse_errors = np.mean(np.square(X_test - X_test_pred), axis=1)
        test_mae_errors = np.mean(np.abs(X_test - X_test_pred), axis=1)
        test_mse = float(np.mean(test_mse_errors))
        test_mae = float(np.mean(test_mae_errors))

        y_pred = (test_mse_errors > threshold).astype(int)

        # 7. Metrikleri hesapla
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        trained_models[model_name] = model
        histories[model_name] = history
        confusion_matrices[model_name] = cm
        test_predictions_cache[model_name] = X_test_pred

        results.append(
            {
                "Model": model_name,
                "Loss_Function": loss_label,
                "Accuracy": round(acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1_Score": round(f1, 4),
                "Test_MSE": round(test_mse, 6),
                "Test_MAE": round(test_mae, 6),
                "Val_MSE": round(val_mse, 6),
                "Threshold": round(threshold, 6),
                "Training_Time_Sec": round(train_time, 3),
            }
        )

    # Sonuç tablosunu yazdır ve results.csv olarak kaydet
    results_df = pd.DataFrame(results)
    results_df.to_csv("results.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 70)
    print("4. MODEL KARŞILAŞTIRMA TABLOSU")
    print("=" * 70)
    print(results_df.to_string(index=False))
    print("\nSonuçlar 'results.csv' dosyasına kaydedildi.")

    # 8. Grafikleri kaydet
    plot_loss_curves(histories, "loss_curves.png")
    plot_confusion_matrices(confusion_matrices, "confusion_matrices.png")
    print("Grafikler 'loss_curves.png' ve 'confusion_matrices.png' olarak kaydedildi.")

    # 9. Doğrulama ortak hatasına (Val MSE) göre en iyi modeli seç ve kaydet
    best_idx = results_df["Val_MSE"].idxmin()
    best_row = results_df.loc[best_idx]
    best_model_name = best_row["Model"]
    best_model = trained_models[best_model_name]

    print("\n" + "=" * 70)
    print("5. EN İYİ MODELİN SEÇİMİ VE KAYDEDİLMESİ")
    print("=" * 70)
    print(
        f"En düşük Val_MSE değerine göre seçilen model: {best_model_name} "
        f"(Val_MSE={best_row['Val_MSE']:.6f}, Threshold={best_row['Threshold']:.6f})"
    )

    model_path = "anomaly_model.keras"
    scaler_path = "scaler.pkl"
    config_path = "config.json"

    best_model.save(model_path)
    joblib.dump(scaler, scaler_path)

    config = {
        "best_model_name": str(best_model_name),
        "loss_function": str(best_row["Loss_Function"]),
        "feature_columns": FEATURE_COLS,
        "excluded_columns": EXCLUDED_COLS,
        "threshold": float(best_row["Threshold"]),
        "threshold_method": "validation_mse_percentile",
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "val_mse": float(best_row["Val_MSE"]),
        "test_mse": float(best_row["Test_MSE"]),
        "test_mae": float(best_row["Test_MAE"]),
        "accuracy": float(best_row["Accuracy"]),
        "precision": float(best_row["Precision"]),
        "recall": float(best_row["Recall"]),
        "f1_score": float(best_row["F1_Score"]),
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "model_path": model_path,
        "scaler_path": scaler_path,
    }
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"Kaydedilen dosyalar: '{model_path}', '{scaler_path}', '{config_path}'")

    # 10. Kaydedilen modeli yeniden yükle ve np.allclose ile doğrula
    print("\n" + "=" * 70)
    print("6. MODEL YENİDEN YÜKLEME VE DOĞRULAMA (np.allclose)")
    print("=" * 70)
    reloaded_model = keras.models.load_model(model_path)
    sample_X = X_test[:10]
    preds_before = test_predictions_cache[best_model_name][:10]
    preds_after = reloaded_model.predict(sample_X, verbose=0)

    is_matching = bool(np.allclose(preds_before, preds_after, rtol=1e-5, atol=1e-6))
    max_abs_diff = float(np.max(np.abs(preds_before - preds_after)))
    print(f"Örnek test kayıt sayısı: {len(sample_X)}")
    print(f"Maksimum mutlak fark: {max_abs_diff:.10f}")
    print(f"np.allclose sonucu (kaydetme öncesi == sonrası): {is_matching}")
    if not is_matching:
        raise ValueError("Kaydedilen model tahminleri orijinal model ile eşleşmiyor!")


if __name__ == "__main__":
    main()
