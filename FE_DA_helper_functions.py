# ---------------------------------------------------------------------------
#  Batch processing helper functions for FE-DA_tests.ipynb
# ---------------------------------------------------------------------------
# Provides batch processing functions (with "_loop" suffix) for preprocessing,
# encoding, splitting, and model training across multiple datasets. Each function
# processes a list of (name, dataframe) tuples and applies the same operation
# to each dataset in batch.
#
# Architecture:
# - Single-dataset functions: Core logic for processing one dataset (e.g., preprocess_for_modeling)
# - Loop functions: Batch wrappers that iterate over datasets (e.g., preprocess_for_modeling_loop)
# - Feature generation: Imported from feature_generation.py (time, weather, holiday, heat, duration features)
#
# Used by FE-DA_tests.ipynb to process multiple feature-enhanced datasets (base, base+time,
# base+weather, base+holiday, base+heatint, etc.) through the same pipeline.
# ---------------------------------------------------------------------------

# Data manipulation
import pandas as pd
import numpy as np

# Display (Jupyter); fallback to print if IPython unavailable
try:
    from IPython.display import display
except ImportError:
    display = print

# Model evaluation and splitting
from sklearn.model_selection import train_test_split
from regression_models import (
        oof_predictions,
        train_duration_on_full,
        train_and_evaluate_model_mlflow,
        test_model_regression, 
        LGBMRegressor,
    )

#---------------------------------
# Preprocessing functions
#---------------------------------

def drop_unneeded_columns(df):
    """
    Drop unneeded columns from a single dataset.
    pickup_datetime and dropoff_datetime are always dropped so models receive only numeric/
    encoded features (avoids DTypePromotionError; time features like pickup_tod already exist where needed).
    
    Args:
        df: DataFrame to preprocess
    
    Returns:
        Preprocessed DataFrame
    """
    # Base columns to drop for all datasets
    columns_to_drop_base = [
        'pickup_datetime', 'dropoff_datetime', 'duration', 'tip_amount', 'mta_tax', 'extra',
        'improvement_surcharge', 'total_amount', 'congestion_surcharge',
        'airport_fee', 'tolls_amount', 'store_and_fwd_flag',
        'pickup_location_id', 'dropoff_location_id',
        'vendor_id', 'pickup_day_of_month' # Getting rid of leakage 
    ]
    df_work = df.copy()
    cols_to_drop = [c for c in columns_to_drop_base if c in df_work.columns]
    df_work = df_work.drop(columns=cols_to_drop)
    return df_work


def one_hot_encode(df, columns_to_encode):
    """
    One-hot encode categorical columns in a single dataframe.
    
    Converts categorical columns into binary indicator columns (one per category).
    Uses drop_first=True to avoid multicollinearity (n categories -> n-1 columns).
    Only encodes columns that exist in the dataframe (handles datasets with different features).
    
    Args:
        df: DataFrame to encode
        columns_to_encode: List of column names to one-hot encode
    
    Returns:
        Encoded DataFrame with categorical columns replaced by binary indicators
    """
    df_work = df.copy()
    
    # One-hot encode only columns that exist in this dataset
    cols_present = [c for c in columns_to_encode if c in df_work.columns]
    # drop_first=True: removes one category to avoid perfect multicollinearity
    df_encoded = pd.get_dummies(df_work, columns=cols_present, drop_first=True)
    return df_encoded

def preprocess_for_modeling_loop(datasets, columns_to_encode):
    """Drop unneeded columns and one-hot encode for a single dataset."""

    preprocessed_datasets = []

    for ds_name, df in datasets:
        print(f"\n[Dataset: {ds_name}] Preprocessing (column dropping and one-hot encoding)...")
        df_work = drop_unneeded_columns(df)
        df_work = one_hot_encode(df_work, columns_to_encode)
        preprocessed_datasets.append((ds_name, df_work))
        print(f"[Dataset: {ds_name}] Preprocessing complete. Shape: {df_work.shape}")
        
    return preprocessed_datasets


#---------------------------------
# Train/test splitting functions
#---------------------------------

def train_test_split_single(df, target_col, test_size=0.3, val_size=0.5, random_state=24):
    """
    Split a single encoded dataset into train/val/test sets.
    
    Creates a 70/15/15 split (train/val/test) by first splitting into train/test (70/30),
    then splitting the test portion into val/test (50/50 of the 30%, so 15% each).
    
    Prevents data leakage by dropping the target column and any other targets from features.
    For fare_amount prediction, drops duration_seconds (but keeps duration_seconds_copy and
    duration_estimated where present).
    
    Args:
        df: Encoded DataFrame
        target_col: Name of target column ('duration_seconds' or 'fare_amount')
        test_size: Proportion for test set (default 0.3, so 30% of total)
        val_size: Proportion of remaining data for validation (default 0.5, so 50% of test_size = 15% of total)
        random_state: Random seed for reproducibility
    
    Returns:
        Tuple (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    # Separate features and target
    # When predicting fare, drop duration_seconds to avoid leakage
    # (duration_seconds_copy and duration_estimated are kept as features where present)
    cols_to_drop = [target_col]
    
    # Drop other target columns to prevent leakage
    if target_col == 'duration_seconds' and 'fare_amount' in df.columns:
        cols_to_drop.append('fare_amount')
    if target_col == 'fare_amount' and 'duration_seconds' in df.columns:
        cols_to_drop.append('duration_seconds')
    
    # Build feature matrix (X) and target vector (y)
    X = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    y = df[target_col]
    
    # First split: train (70%) vs temp (30%)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Second split: temp (30%) -> val (15%) + test (15%)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=val_size, random_state=random_state
    )

    print(f"Training set size: {len(X_train)} samples")
    print(f"Validation set size: {len(X_val)} samples")
    print(f"Test set size: {len(X_test)} samples")

    print("\nFirst 5 rows of X_train:")
    display(X_train.head())
    print("\nFirst 5 rows of y_train:")
    display(y_train.head())
    
    return (X_train, X_val, X_test, y_train, y_val, y_test)


def train_test_split_loop(encoded_datasets, target_col, test_size=0.3, val_size=0.5, random_state=24):
    """
    Split each encoded dataset into train/val/test sets.
    
    Args:
        encoded_datasets: List of (name, encoded_dataframe) tuples
        target_col: Name of target column
        test_size: Proportion for test set (default 0.3)
        val_size: Proportion of remaining data for validation (default 0.5, so val=0.15 of total)
        random_state: Random seed
    
    Returns:
        Dictionary mapping dataset name to (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    splits_by_dataset = {}
    
    for ds_name, df in encoded_datasets:
        print(f"\n[Dataset: {ds_name}] Starting train/test split...")
        splits = train_test_split_single(df, target_col, test_size, val_size, random_state)
        X_train, X_val, X_test, y_train, y_val, y_test = splits
        splits_by_dataset[ds_name] = splits
        
        print(f"[Dataset: {ds_name}] Split complete:")
        print(f"  Training set: {len(X_train):,} samples")
        print(f"  Validation set: {len(X_val):,} samples")
        print(f"  Test set: {len(X_test):,} samples")
    
    return splits_by_dataset


def train_and_evaluate_model_loop(splits_by_dataset, target_col, models=None, test=True):
    """
    Train and evaluate models on each dataset split.
    
    Trains multiple regression models (e.g., Gradient Boosting, LightGBM) on each dataset's
    training set and evaluates them on the validation set. Uses train_and_evaluate_model
    from regression_models.py for the actual training and evaluation logic.
    
    Args:
        splits_by_dataset: Dictionary mapping dataset name to (X_train, X_val, X_test, y_train, y_val, y_test)
        models: Optional list of (name, model) tuples. If None, uses default models from regression_models.
        test: If True, evaluate each model on the validation set and display metrics/plots
    
    Returns:
        Dictionary mapping dataset name to list of (model_name, fitted_model) tuples
    """
    
    models_by_dataset = {}
    
    # Train models for each dataset
    for ds_name, (X_train, X_val, X_test, y_train, y_val, y_test) in splits_by_dataset.items():
        print(f"\n{'=' * 70}")
        print(f"Training models for dataset: {ds_name}")
        print(f"{'=' * 70}")
        
        # Use validation set for evaluation (as per original notebook)
        # Note: X_test parameter is actually used as the evaluation set (X_val)
        fitted = train_and_evaluate_model_mlflow(
            X_train,
            X_val,
            y_train,
            y_val,
            experiment_name=f"{target_col}_prediction",
            X_train_scaled=None,   # optional: pass scaled arrays if using linear regression
            X_val_scaled=None,
            target_name=target_col,
        )
        models_by_dataset[ds_name] = fitted
        
        print(f"[Dataset: {ds_name}] Model training complete.\n")
    
    return models_by_dataset


def run_prediction_feeding_oof_pipeline(
    splits_duration_base,
    splits_fare_base,
    target1="duration_seconds",
    n_splits=5,
    target1_model=None,
    target2_model=None,
    experiment_name=None,
):
    """
    Run the 3-step target1 → target2 pipeline with K-fold OOF.

    STEP 1: K-fold OOF target1 predictions on train set.
    STEP 2: Train target1 on full train; predict on val/test; augment X_target2 with
            target1 predictions (OOF for train, full-model preds for val/test).
    STEP 3: Train target2 on X_target2_augmented; evaluate on val
            (train_and_evaluate_model_mlflow); evaluate on test (test_model_regression).

    Uses BASE dataset only (no extra features). Both splits must come from the same
    base preprocessed data so indices align.

    Args:
        splits_duration_base: Dict with key "base" -> (X_train, X_val, X_test,
                             y_train_dur, y_val_dur, y_test_dur)
        splits_fare_base: Dict with key "base" -> (X_train, X_val, X_test,
                         y_train_fare, y_val_fare, y_test_fare)
        target1: First target to train ("duration_seconds" or "fare_amount").
                 If "duration_seconds": duration → fare (OOF duration augments fare).
                 If "fare_amount": fare → duration (OOF fare augments duration).
        n_splits: K for K-fold OOF (default 5).
        target1_model: Model for target1 (optional). If None, uses LightGBM.
        target2_model: Model for target2 (optional). If None, uses LightGBM.
        experiment_name: MLflow experiment name (default "target1_to_target2_oof").

    Returns:
        dict with keys:
            - target1_model: Fitted target1 model (trained on full train)
            - target2_model: Fitted target2 model
            - oof_target1_train: OOF predictions for target1 on train
            - target1_val_pred: target1 predictions on val
            - target1_test_pred: target1 predictions on test
            - test_metrics: MSE, RMSE, MAE, R2 for target2 on test
    """
    if target1 not in ("duration_seconds", "fare_amount"):
        raise ValueError('target1 must be "duration_seconds" or "fare_amount"')
    target2 = "fare_amount" if target1 == "duration_seconds" else "duration_seconds"

    if "base" not in splits_duration_base or "base" not in splits_fare_base:
        raise ValueError("Both splits_duration_base and splits_fare_base must contain 'base'")

    (X_train_d, X_val_d, X_test_d, y_train_dur, y_val_dur, y_test_dur) = splits_duration_base["base"]
    (X_train_f, X_val_f, X_test_f, y_train_fare, y_val_fare, y_test_fare) = splits_fare_base["base"]

    assert np.array_equal(X_train_d.index, X_train_f.index), "Train indices must match"
    assert np.array_equal(X_val_d.index, X_val_f.index), "Val indices must match"
    assert np.array_equal(X_test_d.index, X_test_f.index), "Test indices must match"

    if target1 == "duration_seconds":
        X_train_1, X_val_1, X_test_1 = X_train_d, X_val_d, X_test_d
        y_train_1, y_val_1, y_test_1 = y_train_dur, y_val_dur, y_test_dur
        X_train_2, X_val_2, X_test_2 = X_train_f, X_val_f, X_test_f
        y_train_2, y_val_2, y_test_2 = y_train_fare, y_val_fare, y_test_fare
        pred_col = "duration_predicted"
        model_label = "Fare (OOF duration)"
    else:
        X_train_1, X_val_1, X_test_1 = X_train_f, X_val_f, X_test_f
        y_train_1, y_val_1, y_test_1 = y_train_fare, y_val_fare, y_test_fare
        X_train_2, X_val_2, X_test_2 = X_train_d, X_val_d, X_test_d
        y_train_2, y_val_2, y_test_2 = y_train_dur, y_val_dur, y_test_dur
        pred_col = "fare_predicted"
        model_label = "Duration (OOF fare)"

    if experiment_name is None:
        experiment_name = f"{target1}_to_{target2}_oof"

    print("=" * 70)
    print(f"Running prediction feeding OOF pipeline for {target1} -> {target2}")
    print("=" * 70)
    print()

    # -------------------------------------------------------------------------
    # TARGET 1
    # -------------------------------------------------------------------------
    print("=" * 70)
    print(f"TARGET 1: {target1}")
    print("=" * 70)
    print("Target1: Generating OOF predictions (K-fold)...")
    oof_target1_train = oof_predictions(
        X_train_1,
        y_train_1,
        n_splits=n_splits,
        model=target1_model,
    )
    print("Target1: OOF predictions generated successfully.")
    print()
    print("Target1: Training on full train for inference...")
    target1_model_fitted = train_duration_on_full(
        X_train_1,
        y_train_1,
        model=target1_model,
    )
    target1_val_pred = target1_model_fitted.predict(X_val_1)
    target1_test_pred = target1_model_fitted.predict(X_test_1)
    print("Target1: Training complete.")
    print()
    print("Target1: Validation results (metrics + plots)...")
    print()
    test_model_regression(X_val_1, y_val_1, target1_model_fitted, target_name=target1)

    # -------------------------------------------------------------------------
    # TARGET 2
    # -------------------------------------------------------------------------
    X_train_aug = X_train_2.copy()
    X_train_aug[pred_col] = oof_target1_train
    X_val_aug = X_val_2.copy()
    X_val_aug[pred_col] = target1_val_pred
    X_test_aug = X_test_2.copy()
    X_test_aug[pred_col] = target1_test_pred

    print()
    print("=" * 70)
    print(f"TARGET 2: {target2} (augmented with target1 predictions)")
    print("=" * 70)
    print("Target2: Training on augmented features...")
    print()
    target2_model_instance = target2_model or LGBMRegressor(
        n_estimators=100, random_state=42, verbose=-1
    )
    fitted_list = train_and_evaluate_model_mlflow(
        X_train_aug,
        X_val_aug,
        y_train_2,
        y_val_2,
        experiment_name=experiment_name,
        models=[(model_label, target2_model_instance)],
        target_name=target2,
    )
    target2_model_fitted = fitted_list[0][1]

    return {
        "target1_model": target1_model_fitted,
        "target2_model": target2_model_fitted,
        "oof_target1_train": oof_target1_train,
        "target1_val_pred": target1_val_pred,
        "target1_test_pred": target1_test_pred,
    }