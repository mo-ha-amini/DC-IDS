import logging
import os
import json
import math
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from hydra.utils import to_absolute_path
from omegaconf import DictConfig
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.preprocessing import MinMaxScaler
import joblib

logger = logging.getLogger(__name__)

def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    # normalize column names (optional, doesn’t drop anything)
    cols = (
        df.columns.str.lower()
        .str.replace("%", "pct_", regex=False)
        .str.replace(r"[^0-9a-z]+", "_", regex=True)
        .str.replace(r"_+", "_", regex=True)
        .str.strip("_")
    )
    df = df.copy()
    df.columns = cols
    return df

def _drop_all_zero_cols(df: pd.DataFrame) -> pd.DataFrame:
    mask_nonzero = (df != 0).any(axis=0)
    return df.loc[:, mask_nonzero]

def _compute_openness(n_train_known: int, n_test_all: int, n_target_test: int) -> float:
    """
    Paper Eq. (23): openness = 1 - (2 * N_train) / (N_test + N_target)
    """
    denom = float(n_test_all + n_target_test)
    if denom <= 0:
        return 0.0
    return 1.0 - ((2.0 * float(n_train_known)) / denom)

def run_preprocess(cfg: DictConfig):
    logger.info("--- Starting Preprocessing ---")

    # -------- paths --------
    raw_data_path   = to_absolute_path(cfg.paths.raw_data)
    processed_dir   = to_absolute_path(cfg.paths.processed_dir)
    scaler_path     = to_absolute_path(cfg.paths.scaler)
    train_data_path = to_absolute_path(cfg.paths.train_data)
    val_data_path   = to_absolute_path(cfg.paths.val_data)
    test_data_path  = to_absolute_path(cfg.paths.test_data)
    class_names_path= to_absolute_path(cfg.paths.class_names)
    os.makedirs(processed_dir, exist_ok=True)

    # -------- load CSV (as strings; we coerce later) --------
    df = pd.read_csv(raw_data_path, low_memory=False, dtype=str)
    df = _clean_columns(df)
    logger.info(f"Loaded raw data from {raw_data_path}. Shape: {df.shape}")

    # label columns
    label_col = str(cfg.data.label_col).lower()
    bin_label_col = str(getattr(cfg.data, "binary_label_col", "") or "").lower()

    assert label_col in df.columns, f"Label column '{label_col}' not found."
    if bin_label_col and bin_label_col in df.columns:
        logger.info(f"Dropping binary label column: '{bin_label_col}'")
        df = df.drop(columns=[bin_label_col], errors="ignore")

    # normalize labels to lower/trim
    df[label_col] = df[label_col].astype(str).str.lower().str.strip()

    # features are *everything else*
    feat_cols = [c for c in df.columns if c != label_col]

    # ---- convert features to numeric; text -> NaN; ±inf -> NaN ----
    X_df = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    X_df = X_df.replace([np.inf, -np.inf], np.nan)

    # ---- drop rows with ANY NaN (paper removes 433 rows) ----
    n_rows_before = X_df.shape[0]
    valid_mask = ~X_df.isna().any(axis=1)
    rows_dropped = int(n_rows_before - valid_mask.sum())
    df = df.loc[valid_mask].reset_index(drop=True)
    X_df = X_df.loc[valid_mask].reset_index(drop=True)
    logger.info(f"Removed {rows_dropped} rows containing null/NaN values.")

    # ---- drop all-zero columns (paper kept 105 after dropping 19 all-zero) ----
    n_feat_before = X_df.shape[1]
    X_df = _drop_all_zero_cols(X_df).astype(np.float32, copy=False)
    features_dropped = int(n_feat_before - X_df.shape[1])
    feat_cols = list(X_df.columns)
    logger.info(f"Removed {features_dropped} all-zero features. Kept {len(feat_cols)} features.")

    # ---- known / unknown (case-insensitive, based on config lists) ----
    known_classes = [s.lower() for s in cfg.data.known_classes]
    unknown_classes = [s.lower() for s in cfg.data.unknown_classes]
    assert set(known_classes).isdisjoint(unknown_classes), "Known/unknown classes overlap."

    y_str = df[label_col].to_numpy()
    mask_known = np.isin(y_str, known_classes)
    mask_unknown = np.isin(y_str, unknown_classes)

    # warn + drop labels not covered by either list
    mask_covered = mask_known | mask_unknown
    if (~mask_covered).any():
        missing = sorted(set(y_str[~mask_covered]))
        logger.warning(f"Dropping {np.sum(~mask_covered)} rows with labels not in config: {missing}")
        X_df = X_df.loc[mask_covered].reset_index(drop=True)
        y_str = y_str[mask_covered]
        mask_known = np.isin(y_str, known_classes)
        mask_unknown = np.isin(y_str, unknown_classes)

    X_known_raw = X_df.to_numpy(dtype=np.float32)[mask_known]
    y_known_str = y_str[mask_known]
    X_unknown_raw = X_df.to_numpy(dtype=np.float32)[mask_unknown]
    y_unknown_str = y_str[mask_unknown]
    logger.info(f"Known samples: {len(y_known_str)} | Unknown samples: {len(y_unknown_str)}")

    # ---- stratified 80/20 split on KNOWN only ----
    train_ratio = 1.0 - float(getattr(cfg.data, "test_size", 0.2))
    stratify_ok = False
    if len(y_known_str) > 0:
        labels, counts = np.unique(y_known_str, return_counts=True)
        stratify_ok = np.all(counts >= 2)

    if stratify_ok:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=train_ratio, random_state=cfg.seed)
        tr_idx, te_idx = next(sss.split(X_known_raw, y_known_str))
    else:
        logger.warning("Stratified split not feasible; falling back to unstratified split.")
        tr_idx, te_idx = train_test_split(
            np.arange(len(X_known_raw)),
            train_size=train_ratio,
            random_state=cfg.seed,
            shuffle=True,
            stratify=None,
        )

    X_train_raw = X_known_raw[tr_idx]
    y_train_known_str = y_known_str[tr_idx]
    X_known_holdout_raw = X_known_raw[te_idx]
    y_known_holdout_str = y_known_str[te_idx]

    # ---- fit MinMax on train-known only (Eq. 22, leakage-free) ----
    logger.info(f"Scaling train-known ({X_train_raw.shape[0]}) and transforming others with the same scaler...")
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_known_holdout = scaler.transform(X_known_holdout_raw).astype(np.float32)
    X_unknown = scaler.transform(X_unknown_raw).astype(np.float32) if X_unknown_raw.size > 0 else X_unknown_raw.astype(np.float32)
    joblib.dump(scaler, scaler_path)
    logger.info("Scaler (MinMax) fitted on train-known only and saved.")

    # ---- label maps (known 0..K-1) ----
    class_to_idx = {c: i for i, c in enumerate(known_classes)}
    idx_to_class = {i: c for c, i in class_to_idx.items()}

    y_train = np.array([class_to_idx[c] for c in y_train_known_str], dtype=np.int64)

    # ---- carve a validation split from train-known for EVT calibration ----
    val_ratio = float(getattr(cfg.data, "val_frac_from_train_known", 0.15))
    stratify_ok2 = False
    if len(y_train) > 0:
        labels2, counts2 = np.unique(y_train, return_counts=True)
        stratify_ok2 = np.all(counts2 >= 2)
    if stratify_ok2:
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=cfg.seed)
        tr2_idx, val_idx = next(sss2.split(X_train, y_train))
    else:
        logger.warning("Stratified split for validation not feasible; using unstratified split.")
        tr2_idx, val_idx = train_test_split(
            np.arange(len(X_train)),
            test_size=val_ratio,
            random_state=cfg.seed,
            shuffle=True,
            stratify=None,
        )

    X_train_final = X_train[tr2_idx]
    y_train_final = y_train[tr2_idx]
    X_val_known = X_train[val_idx]
    y_val_known = y_train[val_idx]

    # ---- test = held-out known + ALL unknown ----
    if X_unknown.size > 0:
        X_test = np.vstack([X_known_holdout, X_unknown]).astype(np.float32)
        y_test_labels = np.concatenate([y_known_holdout_str, y_unknown_str])
    else:
        logger.warning("No UNKNOWN classes found; test set will be closed-set.")
        X_test = X_known_holdout.astype(np.float32)
        y_test_labels = y_known_holdout_str

    # for test labels, keep known indices as 0..K-1 and unknowns as -1 (to match the rest of your pipeline)
    y_test = np.array([class_to_idx.get(lbl, -1) for lbl in y_test_labels], dtype=np.int64)

    # ---- openness metric (optional, logged only) ----
    N_train = int(len(y_train_final))
    N_test_all = int(len(y_test))
    openness = _compute_openness(N_train, N_test_all, N_test_all)
    logger.info(f"Openness: {openness:.6f} (N_train={N_train}, N_test={N_test_all})")

    # ---- save artifacts in the SAME dict format other runners expect ----
    torch.save({"features": torch.tensor(X_train_final, dtype=torch.float32),
                "labels": torch.tensor(y_train_final, dtype=torch.int64)},
               train_data_path)
    torch.save({"features": torch.tensor(X_val_known, dtype=torch.float32),
                "labels": torch.tensor(y_val_known, dtype=torch.int64)},
               val_data_path)
    torch.save({"features": torch.tensor(X_test, dtype=torch.float32),
                "labels": torch.tensor(y_test, dtype=torch.int64)},
               test_data_path)
    with open(class_names_path, "w") as f:
        json.dump(idx_to_class, f, indent=2)

    logger.info("Preprocessing complete.")
    logger.info(f"  Training data (known): {X_train_final.shape}")
    logger.info(f"  Validation data (known): {X_val_known.shape}")
    logger.info(f"  Test data (known+unknown): {X_test.shape}")
    logger.info(f"  Final feature count (state_dim): {X_df.shape[1]}")
    logger.info(f"  Scaler saved to {scaler_path}")
    logger.info(f"  Class map saved to {class_names_path}")
    logger.info("---")
    logger.info("IMPORTANT: Ensure conf/model/dcids.yaml matches these values:")
    logger.info(f"  state_dim: {X_df.shape[1]}")
    logger.info(f"  num_actions: {len(known_classes)}")
