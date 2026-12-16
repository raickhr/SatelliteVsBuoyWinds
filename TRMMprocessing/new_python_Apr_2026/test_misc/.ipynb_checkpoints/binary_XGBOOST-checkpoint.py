#!/usr/bin/env python
# coding: utf-8

# ============================================================
# XGBoost Binary Rain Classification Pipeline
# ============================================================

import os
import numpy as np
import xarray as xr
import pandas as pd

from xgboost import XGBClassifier

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
)

from scipy.stats import theilslopes

os.environ["PYTHONHASHSEED"] = "42"


# ============================================================
# Reproducibility
# ============================================================
def set_seed(seed=42):
    np.random.seed(seed)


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
# Robust trend using Theil-Sen slope
# ============================================================
def robust_theilsen_slope_1d(y):
    y = np.asarray(y, dtype=np.float32)
    valid = np.isfinite(y)

    if np.sum(valid) < 2:
        return np.nan

    x = np.arange(len(y), dtype=np.float32)

    try:
        slope, _, _, _ = theilslopes(y[valid], x[valid])
        return np.float32(slope)
    except Exception:
        return np.nan


# ============================================================
# Extract summary features
# ============================================================
def summarize_sequence_feature(arr, name, center_index=36):
    arr = arr.astype(np.float32)
    n_samples, n_timesteps = arr.shape

    if center_index >= n_timesteps:
        raise ValueError(
            f"center_index={center_index} is outside time dimension "
            f"with length {n_timesteps}."
        )

    valid = np.isfinite(arr)

    with np.errstate(invalid="ignore"):
        mean = np.nanmean(arr, axis=1)
        std = np.nanstd(arr, axis=1)
        amin = np.nanmin(arr, axis=1)
        amax = np.nanmax(arr, axis=1)
        median = np.nanmedian(arr, axis=1)

    first = np.full(n_samples, np.nan, dtype=np.float32)
    last = np.full(n_samples, np.nan, dtype=np.float32)

    for i in range(n_samples):
        idx = np.where(valid[i])[0]
        if idx.size > 0:
            first[i] = arr[i, idx[0]]
            last[i] = arr[i, idx[-1]]

    center = arr[:, center_index].astype(np.float32)

    robust_trend = np.array(
        [robust_theilsen_slope_1d(arr[i]) for i in range(n_samples)],
        dtype=np.float32,
    )

    value_range = amax - amin

    features = np.stack(
        [
            mean,
            std,
            amin,
            amax,
            median,
            first,
            center,
            last,
            robust_trend,
            value_range,
        ],
        axis=1,
    )

    names = [
        f"{name}_mean",
        f"{name}_std",
        f"{name}_min",
        f"{name}_max",
        f"{name}_median",
        f"{name}_first",
        f"{name}_center",
        f"{name}_last",
        f"{name}_robust_trend",
        f"{name}_range",
    ]

    return features, names


# ============================================================
# Build XGBoost input table
# ============================================================
def build_xgb_binary_inputs(
    ds,
    rain_threshold=0.0,
    fill_value=-999.0,
    center_index=36,
):
    check_required_variables(ds)

    def get_var(name):
        return (
            ds[name]
            .transpose("count", "TIME_DELTA_SEC")
            .to_numpy()
            .astype(np.float32)
        )

    rain = ds["nearSurfRain"].transpose("count").to_numpy().astype(np.float32)

    valid_target = np.isfinite(rain)
    valid_target &= rain >= 0.0

    wspd = get_var("WSPD (TAO)")
    wdir = get_var("WDIR (TAO)")
    relh = get_var("RELH (TAO)")
    sst = get_var("SST (TAO)")
    airt = get_var("AIRT (TAO)")
    rho = get_var("rho")

    wdir_rad = np.deg2rad(wdir)
    sin_wdir = np.sin(wdir_rad).astype(np.float32)
    cos_wdir = np.cos(wdir_rad).astype(np.float32)

    sst_minus_airt = (sst - airt).astype(np.float32)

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

    sequence_dict = {
        "WSPD": wspd,
        # "sin_WDIR": sin_wdir,
        # "cos_WDIR": cos_wdir,
        "RELH": relh,
        "SST": sst,
        "AIRT": airt,
        "SST_minus_AIRT": sst_minus_airt,
        "rho": rho,
        "mean_WSPD": mean_wspd,
        "mean_sin_WDIR": mean_sinwdir,
        "mean_cos_WDIR": mean_coswdir,
        "mean_RELH": mean_relh,
        "mean_SST": mean_sst,
        "mean_AIRT": mean_airt,
        "mean_SST_minus_AIRT": mean_sst_minus_airt,
        "mean_rho": mean_rho,
        "std_WSPD": std_wspd,
        "std_WDIR": std_wdir,
        "std_RELH": std_relh,
        "std_SST": std_sst,
        "std_AIRT": std_airt,
        "std_SST_minus_AIRT": std_sst_minus_airt,
        "std_rho": std_rho,
    }

    X_parts = []
    feature_names = []

    for name, arr in sequence_dict.items():
        features, names = summarize_sequence_feature(
            arr,
            name,
            center_index=center_index,
        )
        X_parts.append(features)
        feature_names.extend(names)

    X = np.concatenate(X_parts, axis=1).astype(np.float32)

    X = X[valid_target]
    rain = rain[valid_target]

    y = (rain > rain_threshold).astype(int)

    X[~np.isfinite(X)] = fill_value

    return X, y, rain, feature_names


# ============================================================
# Train / validation / test split
# ============================================================
def train_val_test_split(
    X,
    y,
    rain_raw,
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
        X[train_idx], y[train_idx], rain_raw[train_idx],
        X[val_idx], y[val_idx], rain_raw[val_idx],
        X[test_idx], y[test_idx], rain_raw[test_idx],
    )


# ============================================================
# Class weights
# ============================================================
def compute_class_weight_linear(y, alpha=1.0):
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


def compute_class_weight_sqrt(y, power=0.5):
    y = y.reshape(-1).astype(int)
    counts = np.bincount(y, minlength=2)

    if np.any(counts == 0):
        return {0: 1.0, 1: 1.0}

    total = counts.sum()
    weights = (total / counts) ** power
    weights = weights / weights.min()

    return {0: float(weights[0]), 1: float(weights[1])}


def compute_class_weight_log(y, scale=1.0):
    y = y.reshape(-1).astype(int)
    counts = np.bincount(y, minlength=2)

    if np.any(counts == 0):
        return {0: 1.0, 1: 1.0}

    total = counts.sum()
    weights = 1.0 + scale * np.log(total / counts)
    weights = weights / weights.min()

    return {0: float(weights[0]), 1: float(weights[1])}


def make_sample_weights(y, class_weight):
    y = y.reshape(-1).astype(int)

    if class_weight is None:
        return None

    return np.array([class_weight[int(label)] for label in y], dtype=np.float32)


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
# Evaluation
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
# Main XGBoost training function
# ============================================================
def train_binary_rain_xgb_from_xarray(
    ds,
    rain_threshold=5.0,
    fill_value=-999.0,
    center_index=36,
    seed=42,

    # XGBoost parameters
    n_estimators=1000,
    learning_rate=0.03,
    max_depth=4,
    min_child_weight=5.0,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=2.0,
    reg_alpha=0.0,
    gamma=0.0,

    use_class_weights=True,
    class_weight_type="sqrt",
    linear_class_weight_alpha=0.5,
    sqrt_class_weight_power=0.5,
    log_class_weight_scale=1.0,

    prediction_threshold=0.5,
    tune_threshold=True,
    min_precision=None,
    n_jobs=-1,
):
    set_seed(seed)

    X, y, rain_raw, feature_names = build_xgb_binary_inputs(
        ds,
        rain_threshold=rain_threshold,
        fill_value=fill_value,
        center_index=center_index,
    )

    print("\nInput table shape:")
    print(X.shape)

    print("\nClass counts:")
    print(f"No rain / weak rain: {np.sum(y == 0)}")
    print(f"Rain             : {np.sum(y == 1)}")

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

    class_weight = None
    sample_weight_train = None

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

        elif class_weight_type == "balanced":
            counts = np.bincount(y_train, minlength=2)
            n = counts.sum()
            class_weight = {
                0: float(n / (2.0 * counts[0])),
                1: float(n / (2.0 * counts[1])),
            }

        else:
            raise ValueError(
                "class_weight_type must be one of: "
                "'linear', 'sqrt', 'log', or 'balanced'."
            )

        sample_weight_train = make_sample_weights(y_train, class_weight)

        print("\nClass weights:")
        print(class_weight)

    model = XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_child_weight=min_child_weight,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_lambda=reg_lambda,
        reg_alpha=reg_alpha,
        gamma=gamma,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=seed,
        n_jobs=n_jobs,
    )

    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weight_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    y_val_prob = model.predict_proba(X_val)[:, 1]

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

    y_test_prob = model.predict_proba(X_test)[:, 1]

    classification_results = evaluate_binary_classifier(
        y_true=y_test,
        y_prob=y_test_prob,
        threshold=best_threshold,
    )

    feature_importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    print("\nTop 30 feature importances:")
    print(feature_importance.head(30).to_string(index=False))

    return {
        "model": model,
        "classification_results": classification_results,
        "threshold_info": threshold_info,
        "best_threshold": best_threshold,
        "feature_names": feature_names,
        "feature_importance": feature_importance,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
    }


# ============================================================
# Example usage
# ============================================================
if __name__ == "__main__":

    # folder = "/srv/data2/srai_poseidon/srai_poseidon/observation/SatelliteVsBuoy/downloads/CONSOLIDATED/"
    # file_name = "All_TAO_locs_TRMM_TAO_12HRS_TSERIES_2hrMeanStdDev.nc"

    # ds = xr.open_dataset(folder + file_name)

    # results = train_binary_rain_xgb_from_xarray(
    #     ds,
    #     rain_threshold=5.0,
    #     fill_value=-999.0,
    #     center_index=36,
    #     seed=42,

    #     n_estimators=1000,
    #     learning_rate=0.03,
    #     max_depth=4,
    #     min_child_weight=5.0,
    #     subsample=0.8,
    #     colsample_bytree=0.8,
    #     reg_lambda=2.0,
    #     reg_alpha=0.0,
    #     gamma=0.0,

    #     use_class_weights=True,
    #     class_weight_type="linear",
    #     linear_class_weight_alpha=0.5,

    #     prediction_threshold=0.5,
    #     tune_threshold=True,
    #     min_precision=None,
    #     n_jobs=-1,
    # )
    pass