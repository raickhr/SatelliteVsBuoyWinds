# ============================================================
# Full TensorFlow LSTM pipeline for rain detection from xarray
#
# Predict binary target:
#   nearSurfRain > 5  --> 1
#   nearSurfRain <= 5 --> 0
#
# Expected xarray Dataset variables:
#
# Sequence inputs [count, TIME_DELTA_SEC]:
#   WSPD, WDIR, RELH, SST, AIRT, rho
#
# Target [count]:
#   nearSurfRain
#
# Notes:
# - WDIR is converted to sin/cos
# - Input to LSTM is shaped (samples, timesteps, features)
# - One label per "count" sample
# - Missing values are masked using Masking(mask_value=...)
# ============================================================

import os
import numpy as np
import xarray as xr
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    precision_recall_curve,
    auc,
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
    seq_vars = ["WSPD (TAO)", "WDIR (TAO)", "RELH (TAO)", "SST (TAO)", "AIRT (TAO)", "rho",
                "mean_WSPD", "mean_cosWDIR", "mean_sinWDIR", "mean_RELH", "mean_SST", "mean_AIRT", "mean_SST - AIRT", "mean_rho",
                "std_WSPD", "std_cosWDIR", "std_sinWDIR", "std_RELH", "std_SST", "std_AIRT", "std_SST - AIRT", "std_rho"]
    
    target_var = "nearSurfRain"

    missing = [v for v in seq_vars + [target_var] if v not in ds]
    if missing:
        raise KeyError(f"Missing variables in dataset: {missing}")

    for v in seq_vars:
        if ds[v].dims != ("count", "TIME_DELTA_SEC"):
            raise ValueError(
                f"Variable {v!r} must have dims ('count', 'TIME_DELTA_SEC'). "
                f"Found dims={ds[v].dims}"
            )

    if ds[target_var].dims != ("count",):
        raise ValueError(
            f"Variable {target_var!r} must have dims ('count',). "
            f"Found dims={ds[target_var].dims}"
        )


# ============================================================
# Build feature and target arrays
# ============================================================
def build_lstm_inputs(
    ds,
    rain_threshold=5.0,
    fill_value=-999.0,
):
    """
    Convert xarray dataset to:
        X: (N, T, F)
        y: (N, 1)

    Parameters
    ----------
    ds : xr.Dataset
        Must contain:
        Sequence vars with dims ('count', 'TIME_DELTA_SEC'):
            WSPD, WDIR, RELH, SST, AIRT, rho
        Target var with dims ('count',):
            nearSurfRain

    rain_threshold : float
        Threshold for binary rain detection.

    fill_value : float
        Value used to replace NaN/Inf for masking.

    Returns
    -------
    X : np.ndarray, shape (N, T, F)
    y : np.ndarray, shape (N, 1)
    feature_names : list[str]
    """
    check_required_variables(ds)

    wspd = ds["WSPD (TAO)"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)
    wdir = ds["WDIR (TAO)"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)
    relh = ds["RELH (TAO)"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)
    sst  = ds["SST (TAO)"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)
    airt = ds["AIRT (TAO)"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)
    rho  = ds["rho"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)

    mean_wspd = ds["mean_WSPD"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)
    mean_coswdir = ds["mean_cosWDIR"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)
    mean_sinwdir = ds["mean_sinWDIR"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)
    mean_relh = ds["mean_RELH"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)
    mean_sst  = ds["mean_SST"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)
    mean_airt = ds["mean_AIRT"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)
    mean_sst_minus_airt = ds["mean_SST - AIRT"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)
    mean_rho  = ds["mean_rho"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)

    std_wspd = ds["std_WSPD"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)
    std_coswdir = ds["std_cosWDIR"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)
    std_sinwdir = ds["std_sinWDIR"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)
    std_relh = ds["std_RELH"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)
    std_sst  = ds["std_SST"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)
    std_airt = ds["std_AIRT"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)
    std_sst_minus_airt = ds["std_SST - AIRT"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)
    std_rho  = ds["std_rho"].transpose("count", "TIME_DELTA_SEC").to_numpy().astype(np.float32)

    rain = ds["nearSurfRain"].transpose("count").to_numpy().astype(np.float32)

    # --------------------------------------------------------
    # Circular transform for wind direction
    # --------------------------------------------------------
    wdir_rad = np.deg2rad(wdir)
    wdir_sin = np.sin(wdir_rad).astype(np.float32)
    wdir_cos = np.cos(wdir_rad).astype(np.float32)

    # --------------------------------------------------------
    # Useful derived variable
    # --------------------------------------------------------
    sst_minus_airt = (sst - airt).astype(np.float32)

    # --------------------------------------------------------
    # Stack features: (N, T, F)
    # --------------------------------------------------------
    X = np.stack(
        [
            wspd,
            wdir_sin,
            wdir_cos,
            relh,
            sst,
            airt,
            sst_minus_airt,
            rho,
            mean_wspd,
            mean_coswdir,
            mean_sinwdir,
            mean_relh,
            mean_sst,
            mean_airt,
            mean_sst_minus_airt,
            mean_rho,
            std_wspd,
            std_coswdir,
            std_sinwdir,
            std_relh,
            std_sst,
            std_airt,
            std_sst_minus_airt,
            std_rho,
        ],
        axis=-1,
    ).astype(np.float32)

    feature_names = [
        "WSPD",
        "sin(WDIR)",
        "cos(WDIR)",
        "RELH",
        "SST",
        "AIRT",
        "SST_minus_AIRT",
        "mean_rho",
        "mean_WSPD",
        "mean_sin(WDIR)",
        "mean_cos(WDIR)",
        "mean_RELH",
        "mean_SST",
        "mean_AIRT",
        "mean_SST_minus_AIRT",
        "mean_rho",
        "std_WSPD",
        "std_sin(WDIR)",
        "std_cos(WDIR)",
        "std_RELH",
        "std_SST",
        "std_AIRT",
        "std_SST_minus_AIRT",
        "std_rho",   
    ]

    # --------------------------------------------------------
    # Binary target per count
    # --------------------------------------------------------
    y = (rain > rain_threshold).astype(np.float32).reshape(-1, 1)

    # --------------------------------------------------------
    # Replace invalid X values with fill_value for Masking layer
    # --------------------------------------------------------
    X[~np.isfinite(X)] = fill_value

    if not np.isfinite(y).all():
        raise ValueError("Target contains NaN/Inf values.")

    return X, y, feature_names


# ============================================================
# Train/val/test split
# ============================================================
def train_val_test_split(X, y, train_frac=0.70, val_frac=0.15, seed=42):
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
        X[train_idx], y[train_idx],
        X[val_idx], y[val_idx],
        X[test_idx], y[test_idx],
    )


# ============================================================
# Feature normalization ignoring masked values
# ============================================================
def fit_standardizer(X_train, mask_value=-999.0):
    """
    Compute per-feature mean/std using only non-masked entries.
    X_train shape: (N, T, F)
    """
    n_features = X_train.shape[-1]
    mean = np.zeros(n_features, dtype=np.float32)
    std = np.ones(n_features, dtype=np.float32)

    for f in range(n_features):
        vals = X_train[..., f]
        valid = vals != mask_value
        vals = vals[valid]

        if vals.size == 0:
            mean[f] = 0.0
            std[f] = 1.0
        else:
            mean[f] = np.mean(vals)
            s = np.std(vals)
            std[f] = s if s > 1e-6 else 1.0

    return mean, std


def apply_standardizer(X, mean, std, mask_value=-999.0):
    Xn = X.copy()
    n_features = X.shape[-1]

    for f in range(n_features):
        valid = Xn[..., f] != mask_value
        Xn[..., f][valid] = (Xn[..., f][valid] - mean[f]) / std[f]

    return Xn


# ============================================================
# Class weights for imbalance
# ============================================================
def compute_class_weight_dict(y, alpha=1.0):
    """
    alpha:
        1.0  -> full balancing
        0.0  -> no balancing
        0.5  -> moderate balancing
    """

    y = y.reshape(-1).astype(int)

    n0 = np.sum(y == 0)
    n1 = np.sum(y == 1)

    if n0 == 0 or n1 == 0:
        return {0: 1.0, 1: 1.0}

    n = len(y)

    # fully balanced weights
    w0_bal = n / (2.0 * n0)
    w1_bal = n / (2.0 * n1)

    # interpolate toward 1
    w0 = (1 - alpha) * 1.0 + alpha * w0_bal
    w1 = (1 - alpha) * 1.0 + alpha * w1_bal

    # counts = np.bincount(y)
    # total = len(y)
    
    # # Square root smoothing formula
    # weakened_weights = np.sqrt(total / counts)
    # # Normalize so the smallest weight is roughly 1.0 (optional)
    # weakened_weights /= weakened_weights.min()
    # class_weights_dict = dict(zip(np.unique(y), weakened_weights))
    
    # # log(total / count) + 1 ensures weights stay >= 1.0
    # # weakened_weights = np.log(total / counts) + 1
    # # class_weights_dict = dict(zip(np.unique(y), weakened_weights))

    # return class_weights_dict
    
    return {
        0: float(w0),
        1: float(w1),
    }

# ============================================================
# tf.data pipelines
# ============================================================
def make_tf_dataset(X, y, batch_size=64, training=False):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if training:
        ds = ds.shuffle(buffer_size=min(len(X), 10000), reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

# ============================================================
# Positional Encoding Layer (mask-safe)
# ============================================================
class PositionalEncoding(layers.Layer):
    def __init__(self, max_len, d_model, **kwargs):
        super().__init__(**kwargs)
        self.max_len = max_len
        self.d_model = d_model

        pos = np.arange(max_len)[:, np.newaxis]
        i = np.arange(d_model)[np.newaxis, :]

        angle_rates = 1 / np.power(10000, (2 * (i // 2)) / np.float32(d_model))
        angle_rads = pos * angle_rates

        pe = np.zeros((max_len, d_model))
        pe[:, 0::2] = np.sin(angle_rads[:, 0::2])
        pe[:, 1::2] = np.cos(angle_rads[:, 1::2])

        self.pos_encoding = tf.constant(pe[np.newaxis, ...], dtype=tf.float32)

    def call(self, x):
        seq_len = tf.shape(x)[1]
        return x + self.pos_encoding[:, :seq_len, :]

    def compute_mask(self, inputs, mask=None):
        return mask
        

# ============================================================
# Build LSTM model
# ============================================================
# def build_lstm_model(n_timesteps, n_features, mask_value=-999.0):
#     inputs = keras.Input(shape=(n_timesteps, n_features), name="sequence_input")

#     x = layers.Masking(mask_value=mask_value, name="masking")(inputs)
#     x = layers.LSTM(64, return_sequences=True, dropout=0.2, name="lstm_1")(x)
#     x = layers.LSTM(32, return_sequences=False, dropout=0.2, name="lstm_2")(x)
#     x = layers.Dense(32, activation="relu", name="dense_1")(x)
#     x = layers.Dropout(0.2, name="dropout")(x)
#     outputs = layers.Dense(1, activation="sigmoid", name="rain_probability")(x)

#     model = keras.Model(inputs=inputs, outputs=outputs, name="rain_lstm")

#     model.compile(
#         optimizer=keras.optimizers.Adam(learning_rate=1e-3),
#         loss=keras.losses.BinaryCrossentropy(),
#         metrics=[
#             keras.metrics.BinaryAccuracy(name="accuracy"),
#             keras.metrics.AUC(name="auc"),
#             keras.metrics.Precision(name="precision"),
#             keras.metrics.Recall(name="recall"),
#         ],
#     )

#     return model

def build_lstm_model(n_timesteps, n_features, mask_value=-999.0):
    inputs = keras.Input(shape=(n_timesteps, n_features))

    x = layers.Masking(mask_value=mask_value)(inputs)

    # Add positional encoding
    x = PositionalEncoding(
        max_len=n_timesteps,
        d_model=n_features,
        name="positional_encoding"
    )(x)


    # --------------------------------------------------------
    # LSTM
    # --------------------------------------------------------

    # x = layers.LSTM(
    #     32,
    #     return_sequences=False,
    #     dropout=0.3,
    #     recurrent_dropout=0.1,
    # )(x)

    # --------------------------------------------------------
    # BiLSTM
    # --------------------------------------------------------
    x = layers.Bidirectional(
        layers.LSTM(
            64,
            return_sequences=True,
            dropout=0.2,
            recurrent_dropout=0.0,
        ),
        name="bilstm_1",
    )(x)

    x = layers.Bidirectional(
        layers.LSTM(
            32,
            return_sequences=False,
            dropout=0.2,
            recurrent_dropout=0.0,
        ),
        name="bilstm_2",
    )(x)
    # --------------------------------------------------------
    # BiLSTM
    # --------------------------------------------------------

    

    x = layers.Dense(16, activation="relu")(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=5e-4),
        loss=keras.losses.BinaryCrossentropy(),
        # loss=tf.keras.losses.BinaryFocalCrossentropy(
        #     alpha=0.9,
        #     gamma=2.0
        # ),
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.AUC(name="roc_auc"),
            keras.metrics.AUC(curve="PR", name="pr_auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )

    return model


# ============================================================
# Evaluation helpers
# ============================================================
def evaluate_binary_classifier(y_true, y_prob, threshold=0.5):
    y_true = y_true.reshape(-1).astype(int)
    y_prob = y_prob.reshape(-1)
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, digits=4)

    try:
        roc = roc_auc_score(y_true, y_prob)
    except ValueError:
        roc = np.nan

    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall, precision)

    return {
        "threshold": threshold,
        "confusion_matrix": cm,
        "classification_report": report,
        "roc_auc": roc,
        "pr_auc": pr_auc,
        "y_pred": y_pred,
    }


def print_evaluation_results(results):
    print("\n============================================================")
    print(f"Threshold: {results['threshold']:.3f}")
    print("Confusion Matrix:")
    print(results["confusion_matrix"])
    print(f"ROC AUC: {results['roc_auc']:.4f}")
    print(f"PR  AUC: {results['pr_auc']:.4f}")
    print("\nClassification Report:")
    print(results["classification_report"])
    print("============================================================\n")


# ============================================================
# Main training function
# ============================================================
def train_rain_lstm_from_xarray(
    ds,
    rain_threshold=5.0,
    fill_value=-999.0,
    batch_size=64,
    epochs=50,
    alpha=1.0, 
    seed=42,
    model_save_path=None,
):
    set_seed(seed)

    # --------------------------------------------------------
    # Build arrays
    # --------------------------------------------------------
    X, y, feature_names = build_lstm_inputs(
        ds,
        rain_threshold=rain_threshold,
        fill_value=fill_value,
    )

    print("Feature names:", feature_names)
    print("X shape:", X.shape)  # (N, T, F)
    print("y shape:", y.shape)  # (N, 1)
    print(f"Positive fraction: {y.mean():.4f}")

    # --------------------------------------------------------
    # Split
    # --------------------------------------------------------
    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
    ) = train_val_test_split(X, y, train_frac=0.70, val_frac=0.15, seed=seed)

    print("\nSplit sizes:")
    print("Train:", X_train.shape[0])
    print("Val  :", X_val.shape[0])
    print("Test :", X_test.shape[0])

    # --------------------------------------------------------
    # Normalize using training data only
    # --------------------------------------------------------
    mean, std = fit_standardizer(X_train, mask_value=fill_value)

    X_train = apply_standardizer(X_train, mean, std, mask_value=fill_value)
    X_val   = apply_standardizer(X_val, mean, std, mask_value=fill_value)
    X_test  = apply_standardizer(X_test, mean, std, mask_value=fill_value)

    # --------------------------------------------------------
    # tf.data
    # --------------------------------------------------------
    train_ds = make_tf_dataset(X_train, y_train, batch_size=batch_size, training=True)
    val_ds   = make_tf_dataset(X_val, y_val, batch_size=batch_size, training=False)
    test_ds  = make_tf_dataset(X_test, y_test, batch_size=batch_size, training=False)

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------
    model = build_lstm_model(
        n_timesteps=X.shape[1],
        n_features=X.shape[2],
        mask_value=fill_value,
    )

    model.summary()

    # --------------------------------------------------------
    # Class weights
    # --------------------------------------------------------
    class_weight = compute_class_weight_dict(y_train, alpha)
    print("\nClass weights:", class_weight)

    # --------------------------------------------------------
    # Callbacks
    # --------------------------------------------------------
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_pr_auc",
            mode="max",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-5,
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

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )

    # --------------------------------------------------------
    # Evaluate using built-in metrics
    # --------------------------------------------------------
    test_metrics = model.evaluate(test_ds, return_dict=True, verbose=1)

    print("\nBuilt-in test metrics:")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}")

    # --------------------------------------------------------
    # Probabilities
    # --------------------------------------------------------
    y_prob = model.predict(X_test, verbose=0).reshape(-1)

    results_09 = evaluate_binary_classifier(y_test, y_prob, threshold=0.9)
    print_evaluation_results(results_09)

    results_05 = evaluate_binary_classifier(y_test, y_prob, threshold=0.5)
    print_evaluation_results(results_05)

    results_03 = evaluate_binary_classifier(y_test, y_prob, threshold=0.3)
    print_evaluation_results(results_03)

    out = {
        "model": model,
        "history": history,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "y_prob_test": y_prob,
        "mean": mean,
        "std": std,
        "feature_names": feature_names,
        "test_metrics": test_metrics,
        "eval_threshold_09": results_09,
        "eval_threshold_05": results_05,
        "eval_threshold_03": results_03,
    }

    return out


# ============================================================
# Example usage
# ============================================================
if __name__ == "__main__":
    # Example:
    # ds = xr.open_dataset("my_dataset.nc")
    #
    # results = train_rain_lstm_from_xarray(
    #     ds,
    #     rain_threshold=5.0,
    #     fill_value=-999.0,
    #     batch_size=64,
    #     epochs=50,
    #     seed=42,
    #     model_save_path="best_rain_lstm.keras",
    # )

    pass