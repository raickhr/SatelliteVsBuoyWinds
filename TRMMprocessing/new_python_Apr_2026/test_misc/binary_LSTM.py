#!/usr/bin/env python
# coding: utf-8

# ============================================================
# Full TensorFlow pipeline for binary rain prediction
#
# Predict binary target:
#   nearSurfRain > rain_threshold  -> 1
#   nearSurfRain <= rain_threshold -> 0
#
# Assumption:
#   All time series have fixed length = 73 timesteps.
#   Therefore, no padding and no masking are used.
#
# Architecture:
#   Input sequence
#   -> Channelwise temporal Conv1D
#   -> Pointwise feature mixing
#   -> BiLSTM stack
#   -> Multi-head self-attention
#   -> Global average + max pooling
#   -> Dense binary classification head
# ============================================================

import os
import math
import numpy as np
import xarray as xr
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


# ============================================================
# Reproducibility
# ============================================================
def set_seed(seed=42):
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ============================================================
# Basic checks
# ============================================================
def check_required_variables(ds):
    seq_vars = [
        "WSPD (TAO)", "WDIR (TAO)", "RELH (TAO)", "SST (TAO)",
        "AIRT (TAO)", "rho",
        "mean_WSPD", "mean_cosWDIR", "mean_sinWDIR",
        "mean_RELH", "mean_SST", "mean_AIRT",
        "mean_SST - AIRT", "mean_rho",
        "std_WSPD", "std_cosWDIR", "std_sinWDIR",
        "std_RELH", "std_SST", "std_AIRT",
        "std_SST - AIRT", "std_rho",
    ]

    target_var = "nearSurfRain"

    missing = [v for v in seq_vars + [target_var] if v not in ds]
    if missing:
        raise KeyError(f"Missing variables in dataset: {missing}")

    for v in seq_vars:
        if ds[v].dims != ("count", "TIME_DELTA_SEC"):
            raise ValueError(
                f"{v!r} must have dims ('count', 'TIME_DELTA_SEC'). "
                f"Found dims={ds[v].dims}"
            )

    if ds[target_var].dims != ("count",):
        raise ValueError(
            f"{target_var!r} must have dims ('count',). "
            f"Found dims={ds[target_var].dims}"
        )


# ============================================================
# Build feature and binary target arrays
# ============================================================
def build_lstm_inputs(
    ds,
    rain_threshold=0.1,
    expected_timesteps=73,
    nan_fill_value=0.0,
    include_raw_wdir=False,
):
    check_required_variables(ds)

    def get_var(name):
        return (
            ds[name]
            .transpose("count", "TIME_DELTA_SEC")
            .to_numpy()
            .astype(np.float32)
        )

    wspd = get_var("WSPD (TAO)")
    wdir = get_var("WDIR (TAO)")
    relh = get_var("RELH (TAO)")
    sst = get_var("SST (TAO)")
    airt = get_var("AIRT (TAO)")
    rho = get_var("rho")

    mean_wspd = get_var("mean_WSPD")
    mean_coswdir = get_var("mean_cosWDIR")
    mean_sinwdir = get_var("mean_sinWDIR")
    mean_relh = get_var("mean_RELH")
    mean_sst = get_var("mean_SST")
    mean_airt = get_var("mean_AIRT")
    mean_sst_minus_airt = get_var("mean_SST - AIRT")
    mean_rho = get_var("mean_rho")

    std_wspd = get_var("std_WSPD")
    std_coswdir = get_var("std_cosWDIR")
    std_sinwdir = get_var("std_sinWDIR")
    std_wdir = np.sqrt(std_coswdir**2 + std_sinwdir**2).astype(np.float32)

    std_relh = get_var("std_RELH")
    std_sst = get_var("std_SST")
    std_airt = get_var("std_AIRT")
    std_sst_minus_airt = get_var("std_SST - AIRT")
    std_rho = get_var("std_rho")

    rain = ds["nearSurfRain"].transpose("count").to_numpy().astype(np.float32)

    valid_target = np.isfinite(rain)
    valid_target &= rain >= 0.0

    sst_minus_airt = (sst - airt).astype(np.float32)

    features = [
        wspd,
        relh,
        sst,
        airt,
        sst_minus_airt,
        rho,
        mean_wspd,
        mean_sinwdir,
        mean_coswdir,
        mean_relh,
        mean_sst,
        mean_airt,
        mean_sst_minus_airt,
        mean_rho,
        std_wspd,
        std_wdir,
        std_relh,
        std_sst,
        std_airt,
        std_sst_minus_airt,
        std_rho,
    ]

    feature_names = [
        "WSPD",
        "RELH",
        "SST",
        "AIRT",
        "SST_minus_AIRT",
        "rho",
        "mean_WSPD",
        "mean_sin(WDIR)",
        "mean_cos(WDIR)",
        "mean_RELH",
        "mean_SST",
        "mean_AIRT",
        "mean_SST_minus_AIRT",
        "mean_rho",
        "std_WSPD",
        "std_WDIR",
        "std_RELH",
        "std_SST",
        "std_AIRT",
        "std_SST_minus_AIRT",
        "std_rho",
    ]

    if include_raw_wdir:
        wdir_rad = np.deg2rad(wdir)
        wdir_sin = np.sin(wdir_rad).astype(np.float32)
        wdir_cos = np.cos(wdir_rad).astype(np.float32)

        features.insert(1, wdir_sin)
        features.insert(2, wdir_cos)
        feature_names.insert(1, "sin(WDIR)")
        feature_names.insert(2, "cos(WDIR)")

    X = np.stack(features, axis=-1).astype(np.float32)

    if X.shape[1] != expected_timesteps:
        raise ValueError(
            f"Expected {expected_timesteps} timesteps, but found X.shape[1]={X.shape[1]}"
        )

    X = X[valid_target]
    rain_raw = rain[valid_target]

    y = (rain_raw > rain_threshold).astype(np.float32).reshape(-1, 1)

    # Fixed-length model: no mask. Fill remaining missing feature values.
    X = np.nan_to_num(
        X,
        nan=nan_fill_value,
        posinf=nan_fill_value,
        neginf=nan_fill_value,
    ).astype(np.float32)

    return X, y, rain_raw.reshape(-1, 1), feature_names


# ============================================================
# Train/val/test split
# ============================================================
def train_val_test_split(
    X,
    y,
    y_raw,
    train_frac=0.70,
    val_frac=0.15,
    seed=42,
):
    n = X.shape[0]
    idx = np.arange(n)

    rng = np.random.default_rng(seed)
    rng.shuffle(idx)

    n_train = int(train_frac * n)
    n_val = int(val_frac * n)

    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]

    return (
        X[train_idx], y[train_idx], y_raw[train_idx],
        X[val_idx], y[val_idx], y_raw[val_idx],
        X[test_idx], y[test_idx], y_raw[test_idx],
    )


# ============================================================
# Feature normalization for fixed-length sequences
# ============================================================
def fit_standardizer(X_train):
    mean = np.mean(X_train, axis=(0, 1)).astype(np.float32)
    std = np.std(X_train, axis=(0, 1)).astype(np.float32)
    std = np.where(std > 1e-6, std, 1.0).astype(np.float32)
    return mean, std


def apply_standardizer(X, mean, std):
    return ((X - mean) / std).astype(np.float32)


# ============================================================
# Class weights
# ============================================================
def compute_class_weight_linear(y, alpha=0.3):
    y = y.reshape(-1).astype(int)

    n0 = np.sum(y == 0)
    n1 = np.sum(y == 1)

    if n0 == 0 or n1 == 0:
        return {0: 1.0, 1: 1.0}

    n = len(y)

    w0_bal = n / (2.0 * n0)
    w1_bal = n / (2.0 * n1)

    w0 = 1.0 + alpha * (w0_bal - 1.0)
    w1 = 1.0 + alpha * (w1_bal - 1.0)

    return {0: float(w0), 1: float(w1)}


def compute_class_weight_sqrt(y, power=0.25):
    y = y.reshape(-1).astype(int)
    counts = np.bincount(y, minlength=2)

    if np.any(counts == 0):
        return {0: 1.0, 1: 1.0}

    total = counts.sum()

    weights = (total / counts) ** power
    weights = weights / weights.min()

    return {0: float(weights[0]), 1: float(weights[1])}


def compute_class_weight_log(y, scale=0.5):
    y = y.reshape(-1).astype(int)
    counts = np.bincount(y, minlength=2)

    if np.any(counts == 0):
        return {0: 1.0, 1: 1.0}

    total = counts.sum()

    weights = 1.0 + scale * np.log(total / counts)
    weights = weights / weights.min()

    return {0: float(weights[0]), 1: float(weights[1])}


# ============================================================
# tf.data pipeline
# ============================================================
def make_tf_dataset(X, y, batch_size=64, training=False):
    ds = tf.data.Dataset.from_tensor_slices((X, y))

    if training:
        ds = ds.shuffle(
            buffer_size=min(len(X), 10000),
            reshuffle_each_iteration=True,
        )

    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


# ============================================================
# Conv + BiLSTM + attention + avg/max pooling model
# ============================================================
def build_lstm_classification_model(
    n_timesteps,
    n_features,
    learning_rate=3e-4,
    conv_dropout=0.15,
    lstm_dropout=0.25,
    attention_dropout=0.20,
    dense_dropout=0.35,
):
    inputs = keras.Input(
        shape=(n_timesteps, n_features),
        name="sequence_input",
    )

    x = inputs

    # --------------------------------------------------------
    # Channelwise temporal convolution
    # Each feature gets its own temporal filter.
    # --------------------------------------------------------
    x = layers.Conv1D(
        filters=n_features,
        kernel_size=3,
        padding="same",
        groups=n_features,
        activation="relu",
        name="channelwise_conv_k3",
    )(x)

    x = layers.LayerNormalization(name="channelwise_ln")(x)
    x = layers.Dropout(conv_dropout, name="channelwise_dropout")(x)

    # --------------------------------------------------------
    # Pointwise feature mixing
    # 1x1 convolution mixes variables at each timestep.
    # --------------------------------------------------------
    x = layers.Conv1D(
        filters=64,
        kernel_size=1,
        padding="same",
        activation="relu",
        name="pointwise_feature_mixing_1",
    )(x)

    x = layers.LayerNormalization(name="pointwise_ln_1")(x)
    x = layers.Dropout(0.20, name="pointwise_dropout_1")(x)

    x = layers.Conv1D(
        filters=64,
        kernel_size=1,
        padding="same",
        activation="relu",
        name="pointwise_feature_mixing_2",
    )(x)

    x = layers.LayerNormalization(name="pointwise_ln_2")(x)

    # --------------------------------------------------------
    # BiLSTM stack
    # Output shape after second BiLSTM: (batch, time, 48)
    # because 24 units forward + 24 units backward.
    # --------------------------------------------------------
    x = layers.Bidirectional(
        layers.LSTM(
            48,
            return_sequences=True,
            dropout=lstm_dropout,
            recurrent_dropout=0.0,
        ),
        name="bilstm_1",
    )(x)

    x = layers.Bidirectional(
        layers.LSTM(
            24,
            return_sequences=True,
            dropout=lstm_dropout,
            recurrent_dropout=0.0,
        ),
        name="bilstm_2",
    )(x)

    # --------------------------------------------------------
    # Multi-head self-attention after BiLSTM
    # The LSTM gives contextual hidden states.
    # Attention then learns interactions among all timesteps.
    # --------------------------------------------------------
    attn_output = layers.MultiHeadAttention(
        num_heads=4,
        key_dim=16,
        dropout=attention_dropout,
        name="self_attention",
    )(
        query=x,
        value=x,
        key=x,
    )

    x = layers.Add(name="attention_residual")([x, attn_output])
    x = layers.LayerNormalization(name="attention_ln")(x)

    # Optional feed-forward block after attention, Transformer-style.
    ff = layers.Dense(64, activation="relu", name="attention_ff_dense_1")(x)
    ff = layers.Dropout(0.20, name="attention_ff_dropout")(ff)
    ff = layers.Dense(48, activation=None, name="attention_ff_dense_2")(ff)

    x = layers.Add(name="attention_ff_residual")([x, ff])
    x = layers.LayerNormalization(name="attention_ff_ln")(x)

    # --------------------------------------------------------
    # Temporal pooling
    # Average pooling captures persistent regime information.
    # Max pooling captures brief strong events.
    # --------------------------------------------------------
    avg_pool = layers.GlobalAveragePooling1D(name="avg_pool")(x)
    max_pool = layers.GlobalMaxPooling1D(name="max_pool")(x)

    x = layers.Concatenate(name="avg_max_pool_concat")([avg_pool, max_pool])

    # --------------------------------------------------------
    # Dense classification head
    # --------------------------------------------------------
    x = layers.Dense(64, activation="relu", name="dense_1")(x)
    x = layers.Dropout(dense_dropout, name="dropout_1")(x)

    x = layers.Dense(32, activation="relu", name="dense_2")(x)
    x = layers.Dropout(0.20, name="dropout_2")(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid",
        name="rain_probability",
    )(x)

    model = keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="rain_binary_conv_bilstm_attention_avgmax",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.5),
            keras.metrics.Precision(name="precision", thresholds=0.5),
            keras.metrics.Recall(name="recall", thresholds=0.5),
            keras.metrics.AUC(name="roc_auc", curve="ROC"),
            keras.metrics.AUC(name="pr_auc", curve="PR"),
        ],
    )

    return model


# ============================================================
# Evaluation
# ============================================================
def evaluate_binary_classification(
    y_true,
    y_prob,
    probability_threshold=0.5,
):
    y_true = y_true.reshape(-1).astype(int)
    y_prob = y_prob.reshape(-1)

    y_pred = (y_prob >= probability_threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred)

    report = classification_report(
        y_true,
        y_pred,
        digits=4,
        zero_division=0,
    )

    if len(np.unique(y_true)) == 2:
        roc_auc = roc_auc_score(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)
    else:
        roc_auc = np.nan
        pr_auc = np.nan

    return {
        "confusion_matrix": cm,
        "classification_report": report,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "y_prob": y_prob,
        "y_pred": y_pred,
    }


def print_classification_results(results):
    print("\n============================================================")
    print("Binary rain classification results")
    print("Confusion matrix:")
    print(results["confusion_matrix"])
    print("\nClassification report:")
    print(results["classification_report"])
    print(f"ROC-AUC: {results['roc_auc']:.4f}")
    print(f"PR-AUC : {results['pr_auc']:.4f}")
    print("============================================================\n")


def find_best_f1_threshold(y_true, y_prob):
    y_true = y_true.reshape(-1).astype(int)
    y_prob = y_prob.reshape(-1)

    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)

    if len(thresholds) == 0:
        return 0.5

    precision = precision[:-1]
    recall = recall[:-1]

    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best_idx = np.nanargmax(f1)

    return float(thresholds[best_idx])


def find_threshold_for_min_precision(
    y_true,
    y_prob,
    min_precision=0.5,
):
    y_true = y_true.reshape(-1).astype(int)
    y_prob = y_prob.reshape(-1)

    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)

    if len(thresholds) == 0:
        return 0.5

    precision = precision[:-1]
    recall = recall[:-1]

    valid = precision >= min_precision

    if not np.any(valid):
        return 0.5

    valid_indices = np.where(valid)[0]
    best_local_idx = np.argmax(recall[valid])
    best_idx = valid_indices[best_local_idx]

    return float(thresholds[best_idx])


# ============================================================
# Main training function
# ============================================================
def train_binary_rain_lstm_from_xarray(
    ds,
    rain_threshold=0.1,
    probability_threshold=0.5,
    batch_size=64,
    epochs=60,
    seed=42,
    model_save_path=None,
    use_class_weight=True,
    class_weight_method="sqrt",
    class_weight_alpha=0.25,
    min_precision_target=0.5,
    learning_rate=3e-4,
    expected_timesteps=73,
    nan_fill_value=0.0,
    include_raw_wdir=False,
):
    set_seed(seed)

    X, y, y_raw, feature_names = build_lstm_inputs(
        ds,
        rain_threshold=rain_threshold,
        expected_timesteps=expected_timesteps,
        nan_fill_value=nan_fill_value,
        include_raw_wdir=include_raw_wdir,
    )

    print("Feature names:", feature_names)
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Raw rain target shape:", y_raw.shape)
    print(f"Rain event threshold: nearSurfRain > {rain_threshold}")
    print(f"Mean rain rate: {np.mean(y_raw):.4f}")
    print(f"Median rain rate: {np.median(y_raw):.4f}")
    print(f"Max rain rate: {np.max(y_raw):.4f}")
    print(f"Rain-event fraction: {np.mean(y.reshape(-1) == 1):.4f}")

    (
        X_train, y_train, y_train_raw,
        X_val, y_val, y_val_raw,
        X_test, y_test, y_test_raw,
    ) = train_val_test_split(
        X,
        y,
        y_raw,
        train_frac=0.70,
        val_frac=0.15,
        seed=seed,
    )

    print("\nSplit sizes:")
    print("Train:", X_train.shape[0])
    print("Val  :", X_val.shape[0])
    print("Test :", X_test.shape[0])
    print(f"Train rain-event fraction: {np.mean(y_train.reshape(-1) == 1):.4f}")
    print(f"Val rain-event fraction  : {np.mean(y_val.reshape(-1) == 1):.4f}")
    print(f"Test rain-event fraction : {np.mean(y_test.reshape(-1) == 1):.4f}")

    mean, std = fit_standardizer(X_train)

    X_train = apply_standardizer(X_train, mean, std)
    X_val = apply_standardizer(X_val, mean, std)
    X_test = apply_standardizer(X_test, mean, std)

    train_ds = make_tf_dataset(
        X_train,
        y_train,
        batch_size=batch_size,
        training=True,
    )

    val_ds = make_tf_dataset(
        X_val,
        y_val,
        batch_size=batch_size,
        training=False,
    )

    test_ds = make_tf_dataset(
        X_test,
        y_test,
        batch_size=batch_size,
        training=False,
    )

    model = build_lstm_classification_model(
        n_timesteps=X_train.shape[1],
        n_features=X_train.shape[2],
        learning_rate=learning_rate,
    )

    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_pr_auc",
            mode="max",
            patience=50,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_pr_auc",
            mode="max",
            factor=0.5,
            patience=20,
            min_lr=1e-8,
            verbose=1,
        ),
    ]

    if model_save_path is not None:
        callbacks.append(
            keras.callbacks.ModelCheckpoint(
                filepath=model_save_path,
                monitor="val_pr_auc",
                mode="max",
                save_best_only=True,
                verbose=1,
            )
        )

    if use_class_weight:
        if class_weight_method == "linear":
            class_weight = compute_class_weight_linear(
                y_train,
                alpha=class_weight_alpha,
            )
        elif class_weight_method == "sqrt":
            class_weight = compute_class_weight_sqrt(
                y_train,
                power=class_weight_alpha,
            )
        elif class_weight_method == "log":
            class_weight = compute_class_weight_log(
                y_train,
                scale=class_weight_alpha,
            )
        else:
            raise ValueError(
                "class_weight_method must be 'linear', 'sqrt', or 'log'"
            )

        print("Class weights:", class_weight)
    else:
        class_weight = None

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
        class_weight=class_weight,
    )

    print("\nBuilt-in test metrics:")
    test_metrics = model.evaluate(test_ds, return_dict=True, verbose=1)

    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}")

    y_val_prob = model.predict(X_val, verbose=0).reshape(-1)
    y_test_prob = model.predict(X_test, verbose=0).reshape(-1)

    best_f1_threshold = find_best_f1_threshold(y_val, y_val_prob)

    precision_threshold = find_threshold_for_min_precision(
        y_val,
        y_val_prob,
        min_precision=min_precision_target,
    )

    print(f"\nUser probability threshold: {probability_threshold:.4f}")
    print(f"Best validation F1 threshold: {best_f1_threshold:.4f}")
    print(
        f"Threshold for validation precision >= "
        f"{min_precision_target:.2f}: {precision_threshold:.4f}"
    )

    classification_results = evaluate_binary_classification(
        y_true=y_test,
        y_prob=y_test_prob,
        probability_threshold=probability_threshold,
    )

    print("\nResults using user threshold:")
    print_classification_results(classification_results)

    classification_results_best_f1 = evaluate_binary_classification(
        y_true=y_test,
        y_prob=y_test_prob,
        probability_threshold=best_f1_threshold,
    )

    print("\nResults using best validation F1 threshold:")
    print_classification_results(classification_results_best_f1)

    classification_results_precision = evaluate_binary_classification(
        y_true=y_test,
        y_prob=y_test_prob,
        probability_threshold=precision_threshold,
    )

    print(
        f"\nResults using validation threshold for precision >= "
        f"{min_precision_target:.2f}:"
    )
    print_classification_results(classification_results_precision)

    out = {
        "model": model,
        "history": history,
        "X_train": X_train,
        "y_train": y_train,
        "y_train_raw": y_train_raw,
        "X_val": X_val,
        "y_val": y_val,
        "y_val_raw": y_val_raw,
        "X_test": X_test,
        "y_test": y_test,
        "y_test_raw": y_test_raw,
        "y_test_prob": y_test_prob,
        "mean": mean,
        "std": std,
        "feature_names": feature_names,
        "test_metrics": test_metrics,
        "classification_results": classification_results,
        "classification_results_best_f1": classification_results_best_f1,
        "classification_results_precision": classification_results_precision,
        "rain_threshold": rain_threshold,
        "probability_threshold": probability_threshold,
        "best_f1_threshold": best_f1_threshold,
        "precision_threshold": precision_threshold,
        "class_weight": class_weight,
        "class_weight_method": class_weight_method,
        "class_weight_alpha": class_weight_alpha,
    }

    return out


# ============================================================
# Plotting helper
# ============================================================
def plot_training_history(history):
    import matplotlib.pyplot as plt

    hist = history.history

    metrics = [
        "loss",
        "pr_auc",
        "roc_auc",
        "precision",
        "recall",
    ]

    available_metrics = [
        m for m in metrics
        if m in hist and f"val_{m}" in hist
    ]

    if not available_metrics:
        print("No matching training/validation metrics found.")
        return

    n = len(available_metrics)
    ncols = math.ceil(math.sqrt(n))
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5 * ncols, 4 * nrows),
        squeeze=False,
    )

    axes = axes.flatten()

    for i, metric in enumerate(available_metrics):
        ax = axes[i]

        ax.plot(hist[metric], label=f"Train {metric}", linewidth=2)
        ax.plot(hist[f"val_{metric}"], label=f"Val {metric}", linewidth=2)

        ax.set_title(metric.replace("_", " ").title())
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)
        ax.legend()

    for j in range(len(available_metrics), len(axes)):
        axes[j].axis("off")

    fig.tight_layout()
    plt.show()


# ============================================================
# Example usage
# ============================================================
if __name__ == "__main__":

    folder = "/srv/data2/srai_poseidon/srai_poseidon/observation/SatelliteVsBuoy/downloads/CONSOLIDATED/"
    file_name = "All_TAO_locs_RAIN_10NWINDS_WIND_AIRT_SST_RH_2hrMeanStdDev.nc"

    ds = xr.open_dataset(folder + file_name)

    # results = train_binary_rain_lstm_from_xarray(
    #     ds,
    #     rain_threshold=0.1,
    #     probability_threshold=0.5,
    #     batch_size=64,
    #     epochs=60,
    #     seed=42,
    #     model_save_path="best_binary_rain_conv_bilstm_attention_avgmax.keras",
    #     use_class_weight=True,
    #     class_weight_method="sqrt",
    #     class_weight_alpha=0.25,
    #     min_precision_target=0.5,
    #     learning_rate=3e-4,
    #     expected_timesteps=73,
    #     nan_fill_value=0.0,
    #     include_raw_wdir=False,
    # )

    # plot_training_history(results["history"])

    pass
