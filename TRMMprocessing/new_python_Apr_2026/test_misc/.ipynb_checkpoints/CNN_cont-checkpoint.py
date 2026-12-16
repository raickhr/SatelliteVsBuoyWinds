# CNN-Only Continuous Rain-Rate Regression Pipeline

# ============================================================
# Full TensorFlow CNN-only pipeline for continuous rain-rate
# prediction
#
# Architecture:
#   Channelwise temporal Conv1D
#   -> Pointwise feature mixing
#   -> Dilated temporal Conv1D blocks
#   -> Masked global average pooling
#   -> Dense regression head
# ============================================================

import os
import numpy as np
import xarray as xr
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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
# Build feature and target arrays
# ============================================================
def build_lstm_inputs(
    ds,
    fill_value=-999.0,
    target_transform="log1p",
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
    std_relh = get_var("std_RELH")
    std_sst = get_var("std_SST")
    std_airt = get_var("std_AIRT")
    std_sst_minus_airt = get_var("std_SST - AIRT")
    std_rho = get_var("std_rho")

    rain = ds["nearSurfRain"].transpose("count").to_numpy().astype(np.float32)

    valid_target = np.isfinite(rain)
    valid_target &= rain >= 0.0

    wdir_rad = np.deg2rad(wdir)
    wdir_sin = np.sin(wdir_rad).astype(np.float32)
    wdir_cos = np.cos(wdir_rad).astype(np.float32)

    sst_minus_airt = (sst - airt).astype(np.float32)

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
            mean_sinwdir,
            mean_coswdir,
            mean_relh,
            mean_sst,
            mean_airt,
            mean_sst_minus_airt,
            mean_rho,
            std_wspd,
            std_sinwdir,
            std_coswdir,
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
        "std_sin(WDIR)",
        "std_cos(WDIR)",
        "std_RELH",
        "std_SST",
        "std_AIRT",
        "std_SST_minus_AIRT",
        "std_rho",
    ]

    X = X[valid_target]
    rain = rain[valid_target]

    if target_transform is None:
        y = rain.reshape(-1, 1).astype(np.float32)
    elif target_transform == "log1p":
        y = np.log1p(rain).reshape(-1, 1).astype(np.float32)
    else:
        raise ValueError("target_transform must be None or 'log1p'.")

    X[~np.isfinite(X)] = fill_value

    return X, y, rain.reshape(-1, 1), feature_names


# ============================================================
# Train/val/test split
# ============================================================
def train_val_test_split(X, y, y_raw, train_frac=0.70, val_frac=0.15, seed=42):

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
# tf.data pipelines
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
# Build CNN-only regression model
# ============================================================
def build_lstm_regression_model(
    n_timesteps,
    n_features,
    mask_value=-999.0,
):

    inputs = keras.Input(
        shape=(n_timesteps, n_features),
        name="sequence_input",
    )

    valid_mask = layers.Lambda(
        lambda z: tf.reduce_any(tf.not_equal(z, mask_value), axis=-1),
        output_shape=(n_timesteps,),
        name="valid_timestep_mask",
    )(inputs)

    x = layers.Lambda(
        lambda z: tf.where(
            tf.equal(z, mask_value),
            tf.zeros_like(z),
            z,
        ),
        output_shape=(n_timesteps, n_features),
        name="replace_mask_with_zero",
    )(inputs)

    # --------------------------------------------------------
    # Channelwise temporal convolution
    # --------------------------------------------------------
    x = layers.Conv1D(
        filters=n_features,
        kernel_size=3,
        padding="same",
        groups=n_features,
        activation="relu",
        name="channelwise_temporal_conv_1",
    )(x)

    x = layers.BatchNormalization(name="channelwise_bn_1")(x)

    x = layers.Conv1D(
        filters=n_features,
        kernel_size=5,
        padding="same",
        groups=n_features,
        activation="relu",
        name="channelwise_temporal_conv_2",
    )(x)

    x = layers.BatchNormalization(name="channelwise_bn_2")(x)

    # --------------------------------------------------------
    # Pointwise feature mixing
    # --------------------------------------------------------
    x = layers.Conv1D(
        filters=64,
        kernel_size=1,
        padding="same",
        activation="relu",
        name="pointwise_feature_mixing_1",
    )(x)

    x = layers.BatchNormalization(name="pointwise_bn_1")(x)
    x = layers.Dropout(0.20, name="pointwise_dropout_1")(x)

    # --------------------------------------------------------
    # Dilated temporal CNN blocks
    # --------------------------------------------------------
    x = layers.Conv1D(
        filters=96,
        kernel_size=3,
        padding="same",
        dilation_rate=1,
        activation="relu",
        name="temporal_conv_dilation_1",
    )(x)

    x = layers.BatchNormalization(name="temporal_bn_1")(x)
    x = layers.Dropout(0.20, name="temporal_dropout_1")(x)

    x = layers.Conv1D(
        filters=96,
        kernel_size=3,
        padding="same",
        dilation_rate=2,
        activation="relu",
        name="temporal_conv_dilation_2",
    )(x)

    x = layers.BatchNormalization(name="temporal_bn_2")(x)
    x = layers.Dropout(0.20, name="temporal_dropout_2")(x)

    x = layers.Conv1D(
        filters=128,
        kernel_size=3,
        padding="same",
        dilation_rate=4,
        activation="relu",
        name="temporal_conv_dilation_4",
    )(x)

    x = layers.BatchNormalization(name="temporal_bn_3")(x)
    x = layers.Dropout(0.25, name="temporal_dropout_3")(x)

    x = layers.Conv1D(
        filters=128,
        kernel_size=3,
        padding="same",
        dilation_rate=8,
        activation="relu",
        name="temporal_conv_dilation_8",
    )(x)

    x = layers.BatchNormalization(name="temporal_bn_4")(x)

    # --------------------------------------------------------
    # Final feature projection
    # --------------------------------------------------------
    x = layers.Conv1D(
        filters=128,
        kernel_size=1,
        padding="same",
        activation="relu",
        name="final_pointwise_projection",
    )(x)

    x = layers.BatchNormalization(name="final_projection_bn")(x)

    # --------------------------------------------------------
    # Masked pooling
    # --------------------------------------------------------
    x = MaskedGlobalAveragePooling1D(
        name="masked_global_average_pooling",
    )(x, mask=valid_mask)

    # --------------------------------------------------------
    # Dense regression head
    # --------------------------------------------------------
    x = layers.Dense(128, activation="relu", name="dense_1")(x)
    x = layers.Dropout(0.30, name="dropout_1")(x)

    x = layers.Dense(64, activation="relu", name="dense_2")(x)
    x = layers.Dropout(0.20, name="dropout_2")(x)

    x = layers.Dense(32, activation="relu", name="dense_3")(x)

    outputs = layers.Dense(
        1,
        activation="linear",
        name="rain_rate",
    )(x)

    model = keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="rain_cnn_only_regressor",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=5e-4),
        loss=keras.losses.Huber(delta=1.0),
        metrics=[
            keras.metrics.MeanAbsoluteError(name="mae"),
            keras.metrics.RootMeanSquaredError(name="rmse"),
        ],
    )

    return model


# ============================================================
# Inverse target transform
# ============================================================
def inverse_target_transform(y, target_transform="log1p"):

    y = np.asarray(y).reshape(-1, 1)

    if target_transform is None:
        return y

    if target_transform == "log1p":
        return np.expm1(y)

    raise ValueError("target_transform must be None or 'log1p'.")


# ============================================================
# Regression evaluation
# ============================================================
def evaluate_regression(y_true_raw, y_pred_raw):

    y_true_raw = y_true_raw.reshape(-1)
    y_pred_raw = y_pred_raw.reshape(-1)

    y_pred_raw = np.maximum(y_pred_raw, 0.0)

    mae = mean_absolute_error(y_true_raw, y_pred_raw)
    rmse = np.sqrt(mean_squared_error(y_true_raw, y_pred_raw))
    bias = np.mean(y_pred_raw - y_true_raw)
    r2 = r2_score(y_true_raw, y_pred_raw)
    corr = np.corrcoef(y_true_raw, y_pred_raw)[0, 1]

    return {
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "r2": r2,
        "corr": corr,
        "y_pred_raw": y_pred_raw,
        "y_true_raw": y_true_raw,
    }


# ============================================================
# Main training function
# ============================================================
def train_continuous_rain_cnn_from_xarray(
    ds,
    fill_value=-999.0,
    target_transform="log1p",
    batch_size=64,
    epochs=50,
    seed=42,
    model_save_path=None,
):

    set_seed(seed)

    X, y, y_raw, feature_names = build_lstm_inputs(
        ds,
        fill_value=fill_value,
        target_transform=target_transform,
    )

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

    test_ds = make_tf_dataset(
        X_test,
        y_test,
        batch_size=batch_size,
        training=False,
    )

    model = build_lstm_regression_model(
        n_timesteps=X.shape[1],
        n_features=X.shape[2],
        mask_value=fill_value,
    )

    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_rmse",
            mode="min",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    if model_save_path is not None:
        callbacks.append(
            keras.callbacks.ModelCheckpoint(
                filepath=model_save_path,
                monitor="val_rmse",
                mode="min",
                save_best_only=True,
                verbose=1,
            )
        )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    y_pred = model.predict(X_test, verbose=0)

    y_pred_raw = inverse_target_transform(
        y_pred,
        target_transform=target_transform,
    )

    regression_results = evaluate_regression(
        y_true_raw=y_test_raw,
        y_pred_raw=y_pred_raw,
    )

    return {
        "model": model,
        "history": history,
        "regression_results": regression_results
    }


# ============================================================
# Example usage
# ============================================================
if __name__ == "__main__":

    # folder = "/srv/data2/srai_poseidon/srai_poseidon/observation/SatelliteVsBuoy/downloads/CONSOLIDATED/"
    # file_name = "All_TAO_locs_TRMM_TAO_12HRS_TSERIES_2hrMeanStdDev.nc"

    # ds = xr.open_dataset(folder + file_name)

    # results = train_continuous_rain_lstm_from_xarray(
    #     ds,
    #     fill_value=-999.0,
    #     target_transform="log1p",
    #     batch_size=64,
    #     epochs=50,
    #     seed=42,
    #     model_save_path="best_rain_cnn_only.keras",
    # )

    pass
