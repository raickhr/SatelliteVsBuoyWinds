# CNN-Only Binary Rain Classification Pipeline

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
def build_cnn_binary_inputs(
    ds,
    fill_value=-999.0,
    rain_threshold=5.0,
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
    std_wdir = np.sqrt(std_coswdir**2 + std_sinwdir**2)
    std_relh = get_var("std_RELH")
    std_sst = get_var("std_SST")
    std_airt = get_var("std_AIRT")
    std_sst_minus_airt = get_var("std_SST - AIRT")
    std_rho = get_var("std_rho")

    rain = ds["nearSurfRain"].transpose("count").to_numpy().astype(np.float32)

    valid_target = np.isfinite(rain)
    valid_target &= rain >= 0.0

    # wdir_rad = np.deg2rad(wdir)
    # wdir_sin = np.sin(wdir_rad).astype(np.float32)
    # wdir_cos = np.cos(wdir_rad).astype(np.float32)

    sst_minus_airt = (sst - airt).astype(np.float32)

    X = np.stack(
        [
            wspd,
            # wdir_sin,
            # wdir_cos,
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
            # std_sinwdir,
            # std_coswdir,
            std_wdir,
            std_relh,
            std_sst,
            std_airt,
            std_sst_minus_airt,
            std_rho,
        ],
        axis=-1,
    ).astype(np.float32)

    X = X[valid_target]
    rain = rain[valid_target]

    y = (rain > rain_threshold).astype(np.float32).reshape(-1, 1)

    X[~np.isfinite(X)] = fill_value

    feature_names = [
        "WSPD",
        # "sin(WDIR)",
        # "cos(WDIR)",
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
        # "std_sin(WDIR)",
        # "std_cos(WDIR)",
        "std_WDIR",
        "std_RELH",
        "std_SST",
        "std_AIRT",
        "std_SST_minus_AIRT",
        "std_rho",
    ]

    return X, y, rain.reshape(-1, 1), feature_names


# ============================================================
# Train/val/test split
# ============================================================
def train_val_test_split(X, y, rain_raw, train_frac=0.70, val_frac=0.15, seed=42):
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
        X[train_idx], y[train_idx], rain_raw[train_idx],
        X[val_idx], y[val_idx], rain_raw[val_idx],
        X[test_idx], y[test_idx], rain_raw[test_idx],
    )


# ============================================================
# Feature normalization
# ============================================================
def fit_standardizer(X_train, mask_value=-999.0):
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

    for f in range(X.shape[-1]):
        valid = Xn[..., f] != mask_value
        Xn[..., f][valid] = (Xn[..., f][valid] - mean[f]) / std[f]

    return Xn


# ============================================================
# tf.data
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
# Class weights
# ============================================================
# ============================================================
# 1. Linear interpolation soft class weights
# ============================================================
def compute_class_weight_linear(y, alpha=1.0):
    """
    Linear interpolation between no weighting and full balancing.

    alpha:
        1.0 -> full inverse-frequency balancing
        0.0 -> no weighting
        0.5 -> moderate weighting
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

    # soften toward 1
    w0 = 1.0 + alpha * (w0_bal - 1.0)
    w1 = 1.0 + alpha * (w1_bal - 1.0)

    return {
        0: float(w0),
        1: float(w1),
    }


# ============================================================
# 2. Square-root softened weights
# ============================================================
def compute_class_weight_sqrt(y, power=0.5):
    """
    Power-law softened balancing.

    power:
        1.0 -> full inverse frequency
        0.5 -> sqrt softening
        0.25 -> very soft
    """

    y = y.reshape(-1).astype(int)

    counts = np.bincount(y, minlength=2)

    if np.any(counts == 0):
        return {0: 1.0, 1: 1.0}

    total = counts.sum()

    weights = (total / counts) ** power

    # normalize so smallest weight = 1
    weights = weights / weights.min()

    return {
        0: float(weights[0]),
        1: float(weights[1]),
    }


# ============================================================
# 3. Log softened weights
# ============================================================
def compute_class_weight_log(y, scale=1.0):
    """
    Very gentle weighting.

    scale:
        increases weighting aggressiveness
    """

    y = y.reshape(-1).astype(int)

    counts = np.bincount(y, minlength=2)

    if np.any(counts == 0):
        return {0: 1.0, 1: 1.0}

    total = counts.sum()

    weights = 1.0 + scale * np.log(total / counts)

    # normalize
    weights = weights / weights.min()

    return {
        0: float(weights[0]),
        1: float(weights[1]),
    }


# ============================================================
# Masked average pooling
# ============================================================
class MaskedGlobalAveragePooling1D(layers.Layer):
    def call(self, inputs, mask=None):
        if mask is None:
            return tf.reduce_mean(inputs, axis=1)

        mask = tf.cast(mask[:, :, None], inputs.dtype)
        inputs = inputs * mask

        denom = tf.reduce_sum(mask, axis=1)
        denom = tf.maximum(denom, 1e-6)

        return tf.reduce_sum(inputs, axis=1) / denom

# ============================================================
# Masked Global Max pooling
# ============================================================
class MaskedGlobalMaxPooling1D(layers.Layer):
    def call(self, inputs, mask=None):
        if mask is None:
            return tf.reduce_max(inputs, axis=1)

        mask = tf.cast(mask[:, :, None], inputs.dtype)

        very_negative = tf.ones_like(inputs) * tf.constant(-1e9, inputs.dtype)
        masked_inputs = tf.where(mask > 0, inputs, very_negative)

        return tf.reduce_max(masked_inputs, axis=1)


def residual_dilated_block(
    x,
    filters,
    kernel_size,
    dilation_rate,
    dropout,
    name,
):
    shortcut = x

    x = layers.Conv1D(
        filters=filters,
        kernel_size=kernel_size,
        padding="same",
        dilation_rate=dilation_rate,
        activation="relu",
        name=f"{name}_conv_1",
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn_1")(x)

    x = layers.Conv1D(
        filters=filters,
        kernel_size=kernel_size,
        padding="same",
        dilation_rate=dilation_rate,
        activation=None,
        name=f"{name}_conv_2",
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn_2")(x)

    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv1D(
            filters=filters,
            kernel_size=1,
            padding="same",
            name=f"{name}_shortcut_projection",
        )(shortcut)

    x = layers.Add(name=f"{name}_residual_add")([x, shortcut])
    x = layers.Activation("relu", name=f"{name}_relu")(x)
    x = layers.Dropout(dropout, name=f"{name}_dropout")(x)

    return x


def build_cnn_binary_classifier(
    n_timesteps,
    n_features,
    mask_value=-999.0,
    learning_rate=3e-4,
):
    inputs = keras.Input(
        shape=(n_timesteps, n_features),
        name="sequence_input",
    )

    x = layers.Lambda(
        lambda z: tf.where(
            tf.equal(z, mask_value),
            tf.zeros_like(z),
            z,
        ),
        name="replace_mask_with_zero",
    )(inputs)

    # ========================================================
    # Conv1D block 1 
    # ========================================================

    x = layers.Conv1D(
        filters=32,
        kernel_size=3,
        padding="same",
        activation="relu",
        name="block1_conv_1",
    )(x)
    x = layers.LayerNormalization(name="block1_ln_1")(x)

    x = layers.Conv1D(
        filters=32,
        kernel_size=3,
        padding="same",
        activation="relu",
        name="block1_conv_2",
    )(x)
    x = layers.LayerNormalization(name="block1_ln_2")(x)

    x = layers.Conv1D(
        filters=32,
        kernel_size=3,
        padding="same",
        activation="relu",
        name="block1_conv_3",
    )(x)
    x = layers.LayerNormalization(name="block1_ln_3")(x)
    
    x = layers.MaxPooling1D(
        pool_size=2,
        padding="same",
        name="block1_maxpool",
    )(x)
    x = layers.Dropout(0.20, name="block1_dropout")(x)

    # ========================================================
    # Conv1D block 2 
    # ========================================================

    x = layers.Conv1D(
        filters=64,
        kernel_size=3,
        padding="same",
        activation="relu",
        name="block2_conv_1",
    )(x)
    x = layers.LayerNormalization(name="block2_ln_1")(x)

    x = layers.Conv1D(
        filters=64,
        kernel_size=3,
        padding="same",
        activation="relu",
        name="block2_conv_2",
    )(x)
    x = layers.LayerNormalization(name="block2_ln_2")(x)

    x = layers.Conv1D(
        filters=64,
        kernel_size=3,
        padding="same",
        activation="relu",
        name="block2_conv_3",
    )(x)
    x = layers.LayerNormalization(name="block2_ln_3")(x)
    
    x = layers.MaxPooling1D(
        pool_size=2,
        padding="same",
        name="block2_maxpool",
    )(x)
    x = layers.Dropout(0.20, name="block2_dropout")(x)

    # ========================================================
    # Conv1D block 3 
    # ========================================================

    x = layers.Conv1D(
        filters=128,
        kernel_size=3,
        padding="same",
        activation="relu",
        name="block3_conv_1",
    )(x)
    x = layers.LayerNormalization(name="block3_ln_1")(x)

    x = layers.Conv1D(
        filters=128,
        kernel_size=3,
        padding="same",
        activation="relu",
        name="block3_conv_2",
    )(x)
    x = layers.LayerNormalization(name="block3_ln_2")(x)

    x = layers.Conv1D(
        filters=128,
        kernel_size=3,
        padding="same",
        activation="relu",
        name="block3_conv_3",
    )(x)
    x = layers.LayerNormalization(name="block3_ln_3")(x)
    
    x = layers.MaxPooling1D(
        pool_size=2,
        padding="same",
        name="block3_maxpool",
    )(x)
    #x = layers.Dropout(0.20, name="block3_dropout")(x)


    # ========================================================
    # Pool
    # ========================================================

    avg_pool = layers.GlobalAveragePooling1D(
        name="global_avg_pool",
    )(x)

    max_pool = layers.GlobalMaxPooling1D(
        name="global_max_pool",
    )(x)

    x = layers.Concatenate(name="avg_max_pool_concat")(
        [avg_pool, max_pool]
    )

    # ========================================================
    # Dense classifier head
    # ========================================================
    x = layers.Dense(128, activation="relu", name="dense_128")(x)
    x = layers.LayerNormalization(name="dense_ln_128")(x)
    x = layers.Dropout(0.25, name="dense_dropout_128")(x)

    x = layers.Dense(64, activation="relu", name="dense_64")(x)
    x = layers.LayerNormalization(name="dense_ln_64")(x)
    x = layers.Dropout(0.25, name="dense_dropout_64")(x)
    
    x = layers.Dense(32, activation="relu", name="dense_32")(x)
    x = layers.LayerNormalization(name="dense_ln_32")(x)
    x = layers.Dropout(0.25, name="dense_dropout_32")(x)

    x = layers.Dense(16, activation="relu", name="dense_16")(x)
    x = layers.LayerNormalization(name="dense_ln_16")(x)
    x = layers.Dropout(0.20, name="dense_dropout_16")(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid",
        name="rain_probability",
    )(x)

    model = keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="rain_cnn_binary_classifier",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="roc_auc"),
            keras.metrics.AUC(curve="PR", name="pr_auc"),
        ],
    )

    return model


# ============================================================
# Threshold tuning
# ============================================================
def find_best_threshold(y_true, y_prob, min_precision=None):
    y_true = y_true.reshape(-1).astype(int)
    y_prob = y_prob.reshape(-1)

    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)

    precision = precision[:-1]
    recall = recall[:-1]

    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-8)

    if min_precision is not None:
        valid = precision >= min_precision
        if np.any(valid):
            best_local = np.argmax(f1[valid])
            best_idx = np.where(valid)[0][best_local]
        else:
            best_idx = np.argmax(f1)
    else:
        best_idx = np.argmax(f1)

    return float(thresholds[best_idx]), {
        "precision": float(precision[best_idx]),
        "recall": float(recall[best_idx]),
        "f1": float(f1[best_idx]),
    }


# ============================================================
# Classification evaluation
# ============================================================
def evaluate_binary_classifier(y_true, y_prob, threshold=0.5):
    y_true = y_true.reshape(-1).astype(int)
    y_prob = y_prob.reshape(-1)

    y_pred = (y_prob >= threshold).astype(int)

    print("\nConfusion matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification report:")
    print(classification_report(y_true, y_pred, digits=4))

    results = {
        "threshold": threshold,
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "classification_report": classification_report(
            y_true,
            y_pred,
            digits=4,
            output_dict=True,
        ),
        "y_true": y_true,
        "y_prob": y_prob,
        "y_pred": y_pred,
    }

    if len(np.unique(y_true)) == 2:
        results["roc_auc"] = roc_auc_score(y_true, y_prob)
        results["pr_auc"] = average_precision_score(y_true, y_prob)

        print(f"ROC-AUC: {results['roc_auc']:.4f}")
        print(f"PR-AUC : {results['pr_auc']:.4f}")

    return results


# ============================================================
# Main training function
# ============================================================
def train_binary_rain_cnn_from_xarray(
    ds,
    rain_threshold=5.0,
    fill_value=-999.0,
    batch_size=64,
    epochs=50,
    seed=42,
    model_save_path=None,
    use_class_weights=True,
    class_weight_type="linear",  # options: "linear", "sqrt", "log"
    linear_class_weight_alpha=0.5,
    sqrt_class_weight_power=0.5,
    log_class_weight_scale=1.0,
    prediction_threshold=0.5,
    tune_threshold=True,
    min_precision=None,
):
    set_seed(seed)

    X, y, rain_raw, feature_names = build_cnn_binary_inputs(
        ds,
        fill_value=fill_value,
        rain_threshold=rain_threshold,
    )

    print("\nClass counts:")
    print(f"No rain / weak rain: {np.sum(y.reshape(-1) == 0)}")
    print(f"Rain             : {np.sum(y.reshape(-1) == 1)}")

    (
        X_train, y_train, rain_train_raw,
        X_val, y_val, rain_val_raw,
        X_test, y_test, rain_test_raw,
    ) = train_val_test_split(
        X,
        y,
        rain_raw,
        train_frac=0.70,
        val_frac=0.15,
        seed=seed,
    )

    mean, std = fit_standardizer(X_train, mask_value=fill_value)

    X_train = apply_standardizer(X_train, mean, std, mask_value=fill_value)
    X_val = apply_standardizer(X_val, mean, std, mask_value=fill_value)
    X_test = apply_standardizer(X_test, mean, std, mask_value=fill_value)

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

    model = build_cnn_binary_classifier(
        n_timesteps=X.shape[1],
        n_features=X.shape[2],
        mask_value=fill_value,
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
            monitor="val_loss",
            factor=0.5,
            patience=20,
            min_lr=1e-10,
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

    class_weight = None

    if use_class_weights:
        class_weight_type = class_weight_type.lower()

        if class_weight_type == "linear":
            class_weight = compute_class_weight_linear(
                y_train,
                alpha=linear_class_weight_alpha,
            )

        elif class_weight_type == "sqrt":
            class_weight = compute_class_weight_sqrt(
                y_train,
                power=sqrt_class_weight_power,
            )

        elif class_weight_type == "log":
            class_weight = compute_class_weight_log(
                y_train,
                scale=log_class_weight_scale,
            )

        else:
            raise ValueError(
                "class_weight_type must be one of: "
                "'linear', 'sqrt', or 'log'."
            )

        print("\nClass weights:")
        print(class_weight)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=1,
    )

    # Tune threshold using validation data
    y_val_prob = model.predict(X_val, verbose=0)

    best_threshold = prediction_threshold
    threshold_info = None

    if tune_threshold:
        best_threshold, threshold_info = find_best_threshold(
            y_val,
            y_val_prob,
            min_precision=min_precision,
        )

        print("\nBest validation threshold:")
        print(f"threshold = {best_threshold:.4f}")
        print(threshold_info)

    # Final test evaluation
    y_test_prob = model.predict(X_test, verbose=0)

    classification_results = evaluate_binary_classifier(
        y_true=y_test,
        y_prob=y_test_prob,
        threshold=best_threshold,
    )

    return {
        "model": model,
        "history": history,
        "classification_results": classification_results,
        "threshold_info": threshold_info,
        "best_threshold": best_threshold,
        "feature_names": feature_names,
        "standardizer_mean": mean,
        "standardizer_std": std,
    }


# ============================================================
# Example usage
# ============================================================
if __name__ == "__main__":

    # folder = "/srv/data2/srai_poseidon/srai_poseidon/observation/SatelliteVsBuoy/downloads/CONSOLIDATED/"
    # file_name = "All_TAO_locs_TRMM_TAO_12HRS_TSERIES_2hrMeanStdDev.nc"

    # ds = xr.open_dataset(folder + file_name)

    # results = train_binary_rain_cnn_from_xarray(
    #     ds,
    #     rain_threshold=5.0,
    #     fill_value=-999.0,
    #     batch_size=64,
    #     epochs=50,
    #     seed=42,
    #     model_save_path=None,
    #     use_class_weights=True,
    #     class_weight_type="linear",  # options: "linear", "sqrt", "log"
    #     linear_class_weight_alpha=0.5,
    #     sqrt_class_weight_power=0.5,
    #     log_class_weight_scale=1.0,
    #     prediction_threshold=0.5,
    #     tune_threshold=True,
    #     min_precision=None,
    # )
    pass