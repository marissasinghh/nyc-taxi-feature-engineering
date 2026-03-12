# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
#  Regression training and evaluation for NYC taxi targets
# ---------------------------------------------------------------------------
# Provides train_and_evaluate_model (and MLflow variant) for trip duration / fare_amount
# prediction. Uses unscaled data for tree-based models and optional scaled data for
# Linear Regression. Includes plot_regression_diagnostics and test_model_regression
# for metrics (MSE, RMSE, MAE, R²) and predicted-vs-actual / squared-error plots.
# Also provides evaluate_regression_metrics (metrics dict only) and tune_lightgbm_cv
# for hyperparameter tuning. OOF and full-train helpers for duration→fare pipeline.
# ---------------------------------------------------------------------------

# Metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Plots
import matplotlib.pyplot as plt
import numpy as np

# Models 
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.model_selection import cross_val_predict, KFold, GridSearchCV

# MLflow 
try:
    import mlflow
    from mlflow import sklearn as mlflow_sklearn
except ImportError:
    mlflow = None


def plot_regression_diagnostics(y_true, y_pred, target_name):
    """
    Plots predicted-vs-actual and squared-error distribution for regression results.
    Pure visualization; no metric computation or printing.

    Args:
        y_true: Actual target values (1d array-like).
        y_pred: Predicted values (1d array-like).
        target_name: Target column name for axis labels ('duration_seconds' or 'fare_amount').
    """
    y_true = np.asarray(y_true).squeeze()
    y_pred = np.asarray(y_pred).squeeze()

    # Axis labels based on target
    if target_name == "fare_amount":
        xlabel, ylabel = "Actual fare ($)", "Predicted fare ($)"
        sq_label, sq_unit = "Squared error", "$ squared units"
    else:
        xlabel, ylabel = "Actual duration (s)", "Predicted duration (s)"
        sq_label, sq_unit = "Squared error", "s squared units"

    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.3, s=5)
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([0, max_val], [0, max_val], "k--", label="Perfect Prediction")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title("Predicted vs Actual")
    plt.legend()
    plt.tight_layout()
    plt.show()

    sq_errors = (y_true - y_pred) ** 2
    cap = np.percentile(sq_errors, 99)
    sq_capped = np.minimum(sq_errors, cap)
    n_above = np.sum(sq_errors > cap)
    plt.figure(figsize=(6, 4))
    plt.hist(sq_capped, bins=50, edgecolor="none", alpha=0.8)
    plt.xlabel(f"{sq_label} ({sq_unit})")
    plt.ylabel("Count")
    plt.title("Distribution of Squared Errors")
    if n_above > 0:
        plt.annotate(f"99th Percentile ≈ {cap:.0f}", xy=(0.98, 0.95), xycoords="axes fraction", ha="right", va="top", fontsize=8)
    plt.tight_layout()
    plt.show()


def compute_regression_metrics(y_true, y_pred):
    """
    Compute MSE, RMSE, MAE, and R2 for regression predictions.
    Single source of truth for metric computation; used by test_model_regression,
    train_and_evaluate_model_mlflow, and evaluate_regression_metrics.

    Args:
        y_true: Actual target values (1d array-like).
        y_pred: Predicted values (1d array-like).

    Returns:
        tuple: (mse, rmse, mae, r2).
    """
    y_true = np.asarray(y_true).squeeze()
    y_pred = np.asarray(y_pred).squeeze()
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    print(f"  MSE:  {mse:.2f}")
    print(f"  RMSE: {rmse:.2f}")
    print(f"  MAE:  {mae:.2f}")
    print(f"  R2:   {r2:.4f}")

    return mse, rmse, mae, r2


def test_model_regression(X_test, y_test, model, target_name):
    """
    Evaluates a trained regression model on a test set (e.g. for trip duration prediction).

    Computes MSE, RMSE, MAE, and R², and plots predicted vs actual values and squared-error distribution.

    Args:
        X_test (np.ndarray): Test set feature data.
        y_test (np.ndarray): True target values (e.g. duration in seconds).
        model: A trained regressor with .predict(X).

    Returns:
        tuple: (mse, rmse, mae, r2)
    """
    try:
        y_pred = model.predict(X_test)
        y_test = np.asarray(y_test).squeeze()

        # Show plots first so printed results are not cut off
        try:
            plot_regression_diagnostics(y_test, y_pred, target_name=target_name)
        except Exception as e:
            print(f"  [Plot skipped: {e}]")
        
        mse, rmse, mae, r2 = compute_regression_metrics(y_test, y_pred)

        return mse, rmse, mae, r2
    except Exception as e:
        print(f"  [Evaluation failed: {e}]")
        return np.nan, np.nan, np.nan, np.nan

# Linear models benefit from scaled features; tree-based models do not (scale-invariant splits).
LINEAR_MODELS_USE_SCALED = {"Linear Regression"}

DEFAULT_MODELS = [
    # Only using Gradient Boosting and LightGBM for now (best results)
    # ("Linear Regression", LinearRegression()),
    # ("Gradient Boosting", GradientBoostingRegressor(max_depth=8, random_state=42)),
    # ("Random Forest", RandomForestRegressor(n_estimators=100, random_state=42)),
    # ("Decision Tree", DecisionTreeRegressor(random_state=42)),
    # ("XGBoost", XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)),
    ("LightGBM", LGBMRegressor(n_estimators=100, random_state=42, verbose=-1)),
]

def train_and_evaluate_model(
    X_train,
    X_test,
    y_train,
    y_test,
    X_train_scaled=None,
    X_test_scaled=None,
    models=None,
    test=True,
):
    """
    Trains and evaluates regression models for predicting a continuous target (e.g. trip duration).

    Trains each model on the training data, evaluates on the test set with MSE, RMSE, MAE, R²,
    predicted-vs-actual plot, and distribution of squared errors.

    Use unscaled X_train/X_test for tree-based models (Decision Tree, Random Forest, Gradient
    Boosting, XGBoost, LightGBM). Optionally pass X_train_scaled/X_test_scaled so that Linear
    Regression is trained on scaled features; if omitted, all models use X_train/X_test.

    Args:
        X_train, X_test: Feature matrices (unscaled; used for tree-based models and for all if no scaled data).
        y_train, y_test: Target values (e.g. duration in seconds).
        X_train_scaled, X_test_scaled: Optional scaled features; if both provided, used only for Linear Regression.
        models: Optional list of (name, model) tuples. If None, uses default regression models.
        test: If True, evaluate each model on the test set and plot.

    Returns:
        list: [(name, fitted_model), ...]
    """

    if not models:
        models = DEFAULT_MODELS

    use_scaled = (
        X_train_scaled is not None
        and X_test_scaled is not None
    )

    fitted = []
    for name, model in models:
        if use_scaled and name in LINEAR_MODELS_USE_SCALED:
            tr, te = X_train_scaled, X_test_scaled
        else:
            tr, te = X_train, X_test
        print("#" * 20, f" {name} ", "#" * 20)
        model.fit(tr, y_train)
        fitted.append((name, model))
        if test:
            test_model_regression(te, y_test, model)
    return fitted


def train_and_evaluate_model_mlflow(
    X_train,
    X_val,
    y_train,
    y_val,
    experiment_name=None,
    models=None,
    X_train_scaled=None,
    X_val_scaled=None,
    target_name=None,
):
    """
    Trains the same set of regression models as train_and_evaluate_model, but each run
    is wrapped in mlflow.start_run() with validation metrics logged (MSE, RMSE, MAE, R²).

    Use unscaled X_train/X_val for tree-based models. Optionally pass X_train_scaled/X_val_scaled
    so that Linear Regression is trained and evaluated on scaled features.

    Args:
        X_train, X_val: Feature matrices (unscaled; used for tree-based models).
        y_train, y_val: Target values.
        X_train_scaled, X_val_scaled: Optional; if both provided, used only for Linear Regression.
        experiment_name: If provided and mlflow is available, calls mlflow.set_experiment(...).
        models: Optional list of (name, model) tuples. If None, uses DEFAULT_MODELS.

    Returns:
        list: [(name, fitted_model), ...]
    """
    if mlflow is None:
        raise ImportError("mlflow is required for train_and_evaluate_model_mlflow. Install with: pip install mlflow")

    if not models:
        models = DEFAULT_MODELS

    if experiment_name:
        mlflow.set_experiment(experiment_name)

    use_scaled = X_train_scaled is not None and X_val_scaled is not None

    fitted = []
    for name, model in models:
        if use_scaled and name in LINEAR_MODELS_USE_SCALED:
            tr, val = X_train_scaled, X_val_scaled
        else:
            tr, val = X_train, X_val

        with mlflow.start_run():
            mlflow.log_param("model", name)
            print(f"Training {name}...")
            model.fit(tr, y_train)
            print(f"{name} training complete.")

            y_pred_val = model.predict(val)

            print()
            print("Validation results (metrics + plots)...")
            print()
            plot_regression_diagnostics(y_val, y_pred_val, target_name=target_name)

            mse, rmse, mae, r2 = compute_regression_metrics(y_val, y_pred_val)

            mlflow.log_metric("mse", mse)
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("r2", r2)
            
            mlflow_sklearn.log_model(model, "model")

        fitted.append((name, model))
    return fitted


# ---------------------------------------------------------------------------
#  Duration → Fare pipeline: K-fold OOF and inference
# ---------------------------------------------------------------------------


def oof_predictions(X_train, y_train, n_splits=5, random_state=42, model=None):
    """
    Generate out-of-fold (OOF) predictions using K-fold cross-validation.
    
    For each fold, train the duration model on K-1 folds and predict on the held-out fold.
    No row in X_train sees its own prediction during training (prevents leakage).
    
    Args:
        X_train: Training feature matrix (base features only).
        y_train: Training target 1 (duration_seconds or fare_amount).
        n_splits: Number of folds (default 5).
        random_state: Random seed for KFold (default 42).
        model: Model instance to use (e.g. LGBMRegressor(...)). If None, uses LightGBM.
    
    Returns:
        np.ndarray: OOF predictions, same length as X_train (aligned by row index).
    """
    
    if model is None:
        model = LGBMRegressor(n_estimators=100, random_state=42, verbose=-1)
    
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof = cross_val_predict(model, X_train, y_train, cv=cv)
    return np.asarray(oof).flatten()


def train_duration_on_full(X_train, y_train, model=None):
    """
    Train the duration model on the full training set (for inference).
    
    Args:
        X_train: Full training feature matrix.
        y_train: Full training target 1 (duration_seconds or fare_amount).
        model: Model instance. If None, uses LightGBM.
    
    Returns:
        Fitted model.
    """
    
    if model is None:
        model = LGBMRegressor(n_estimators=100, random_state=42, verbose=-1)
    model.fit(X_train, y_train)
    return model


# ---------------------------------------------------------------------------
#  Metrics and hyperparameter tuning helpers
# ---------------------------------------------------------------------------


def evaluate_regression_metrics(X_val, y_val, model):
    """
    Compute validation metrics for a trained regression model (no plots or printing).

    Used by tuning and baseline-vs-tuned comparison to get a metrics dict without
    running full diagnostics.

    Args:
        X_val: Validation feature matrix (array-like or DataFrame).
        y_val: Validation target values (1d array-like).
        model: Fitted regressor with .predict(X).

    Returns:
        dict: Keys "MSE", "RMSE", "MAE", "R2" with float values.
    """
    y_val = np.asarray(y_val).squeeze()
    y_pred = model.predict(X_val)
    mse, rmse, mae, r2 = compute_regression_metrics(y_val, y_pred)

    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}


def tune_lightgbm_cv(
    X_train,
    y_train,
    param_grid,
    cv=3,
    scoring="neg_mean_squared_error",
    random_state=42,
    n_jobs=-1,
    verbose=1,
):
    """
    Run GridSearchCV for LightGBM regressor and return the fitted search object.

    Use .best_estimator_ for the best model and .best_params_ for the chosen
    hyperparameters. Evaluates on the same data via cross-validation only;
    does not use a separate validation set.

    Args:
        X_train: Training feature matrix.
        y_train: Training target values.
        param_grid: Dict of parameter names to lists of values (e.g. {"max_depth": [6, 10]}).
        cv: Number of CV folds (default 3).
        scoring: Sklearn scorer (default "neg_mean_squared_error").
        random_state: Random seed for reproducibility (default 42).
        n_jobs: Number of parallel jobs (default -1).
        verbose: Verbosity level for GridSearchCV (default 1).

    Returns:
        GridSearchCV: Fitted search object; use .best_estimator_ and .best_params_.
    """
    # n_jobs=1 in the estimator so GridSearchCV's n_jobs parallelizes fits without thread thrashing
    base_model = LGBMRegressor(random_state=random_state, verbose=2, n_jobs=1)
    search = GridSearchCV(
        base_model,
        param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    print(" Grid search: fitting...")
    search.fit(X_train, y_train)
    print(" Grid search: done.")

    return search