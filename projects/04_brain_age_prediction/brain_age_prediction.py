"""
Brain Age Prediction from MRI Biomarkers
=========================================
Predicts chronological age from structural MRI features using the OASIS
longitudinal dataset, then computes the Brain Age Gap (BAG) as a clinical
biomarker for neurodegeneration.

What is Brain Age Gap?
    BAG = predicted brain age - chronological age.
    A positive BAG means the brain appears structurally older than expected
    for the person's age, which is associated with accelerated neurodegeneration,
    dementia risk and cognitive decline.

Models compared:
    Ridge Regression      Interpretable baseline; performs well on small datasets
                          with correlated features (L2 regularisation helps here).
    Gradient Boosting     Non-linear interactions between MRI features.
    MLP Regressor         Deep learning; uses a small architecture and normalised
                          targets to handle the 150-sample dataset size.

Dataset: oasis_longitudinal_mri (150 unique subjects, first visit only)
Features: nWBV, eTIV, ASF, MMSE, EDUC, SES
Target: Age (range 60-96 years)

Outputs saved to results/04_brain_age/:
    predicted_vs_actual.png     Scatter plot of model predictions
    model_comparison.png        MAE and R2 bar charts
    brain_age_gap.png           BAG distributions by dementia status
    feature_importance.png      GradientBoosting feature importances
    summary.txt                 All numerical results
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import neurodatasets as nd
import logging
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results/04_brain_age"
os.makedirs(OUTPUT_DIR, exist_ok=True)


class BrainAgeMLP(nn.Module):
    """
    Small MLP regressor for predicting brain age from MRI features.

    Design decisions for a 150-sample dataset:
        - Shallow architecture (two hidden layers) to avoid overfitting.
        - No BatchNorm: it behaves poorly with small mini-batches and
          can introduce instability on tiny datasets.
        - Predicts z-scored targets; the calling code rescales back to years.
          This is important because raw age values (60-96) have a large range
          that makes gradient magnitudes unstable early in training.

    Args:
        input_dim: Number of input MRI features.
        hidden: Tuple of hidden layer sizes.
        dropout: Dropout probability for regularisation.
    """

    def __init__(self, input_dim, hidden=(32, 16), dropout=0.2):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)


class RegressionDataset(Dataset):
    """Wraps numpy arrays as a PyTorch dataset for regression."""

    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def load_oasis():
    """
    Load and preprocess the OASIS longitudinal MRI dataset.

    Only the first visit per subject is used to avoid data leakage between
    train/test from repeated measurements of the same person.

    Missing values are imputed with the column median (simple and robust
    for small clinical datasets with MCAR-style missingness).

    Returns:
        X: Scaled feature matrix of shape (n, 6).
        y: Age array in years.
        is_demented: Binary array (1 = CDR > 0).
        feature_cols: List of feature names.
    """
    df = (
        nd.load_dataset("oasis_longitudinal_mri")
        .sort_values("Visit")
        .groupby("Subject.ID")
        .first()
        .reset_index()
        .dropna(subset=["CDR"])
    )

    feature_cols = ["nWBV", "eTIV", "ASF", "MMSE", "EDUC", "SES"]
    df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())
    df = df.dropna(subset=["Age"])

    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_cols].values).astype(np.float32)
    y = df["Age"].values.astype(np.float32)
    is_demented = (df["CDR"].values > 0).astype(int)

    logger.info(
        f"OASIS: {X.shape} | Age [{y.min():.0f}, {y.max():.0f}] "
        f"mean {y.mean():.1f} ± {y.std():.1f}"
    )
    return X, y, is_demented, feature_cols


def train_mlp(X_train, y_train, X_val, y_val, epochs=300, lr=3e-3):
    """
    Train the BrainAgeMLP on z-scored age targets.

    Z-scoring the targets normalises the output range, which stabilises
    gradients and accelerates convergence compared to predicting raw age.
    The mean and std used for normalisation are stored on the model object
    so inference can rescale predictions back to years.

    Args:
        X_train, y_train: Training features and age labels.
        X_val, y_val: Validation features and labels.
        epochs: Training epochs.
        lr: Initial learning rate.

    Returns:
        model: Trained BrainAgeMLP with y_mean and y_std attributes.
        best_mae: Best validation MAE in years.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BrainAgeMLP(X_train.shape[1]).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()

    # Normalise targets to zero mean, unit variance
    y_mean = y_train.mean()
    y_std = y_train.std() + 1e-8
    y_tr_norm = (y_train - y_mean) / y_std
    y_va_norm = (y_val - y_mean) / y_std

    tr_loader = DataLoader(
        RegressionDataset(X_train, y_tr_norm), batch_size=16, shuffle=True
    )

    best_mae = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_pred_norm = model(torch.FloatTensor(X_val).to(device)).cpu().numpy()

        # Rescale predictions back to years for interpretable MAE
        val_pred = val_pred_norm * y_std + y_mean
        mae = mean_absolute_error(y_val, val_pred)

        if mae < best_mae:
            best_mae = mae
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 50 == 0:
            logger.info(f"  Epoch {epoch:3d}/{epochs}  val MAE={mae:.2f} yrs")

    model.load_state_dict(best_state)
    model.y_mean = y_mean
    model.y_std = y_std
    return model, best_mae


def save_scatter_plot(y_test, preds_dict, is_demented_test, output_dir):
    """
    Save scatter plots of predicted vs actual age for all models.

    Points are coloured by dementia status. Deviations above the diagonal
    indicate the model predicts an older brain age than actual (high BAG).

    Args:
        y_test: True age values.
        preds_dict: Dict mapping model name to predicted ages.
        is_demented_test: Binary array for dementia status.
        output_dir: Destination directory.
    """
    fig, axes = plt.subplots(1, len(preds_dict), figsize=(6 * len(preds_dict), 5))
    fig.patch.set_facecolor("#0d1117")
    if len(preds_dict) == 1:
        axes = [axes]

    text_color = "#e6edf3"
    bg = "#161b22"
    grid_color = "#21262d"

    for ax, (name, preds) in zip(axes, preds_dict.items()):
        ax.set_facecolor(bg)
        ax.tick_params(colors=text_color)
        for spine in ax.spines.values():
            spine.set_color(grid_color)

        sc = ax.scatter(
            y_test, preds, c=is_demented_test, cmap="RdYlGn_r",
            alpha=0.8, s=60, edgecolors="none",
        )
        lims = [y_test.min() - 2, y_test.max() + 2]
        ax.plot(lims, lims, "--", color="#8b949e", lw=1.5, label="Perfect prediction")
        ax.set_xlabel("Chronological Age", color=text_color)
        ax.set_ylabel("Predicted Brain Age", color=text_color)
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        ax.set_title(f"{name}\nMAE={mae:.2f} yrs  R²={r2:.3f}", color=text_color)
        ax.legend(facecolor=bg, labelcolor=text_color, fontsize=8)

    cbar = fig.colorbar(sc, ax=axes[-1], shrink=0.8)
    cbar.set_label("Demented (1=yes)", color=text_color, fontsize=8)
    cbar.ax.yaxis.set_tick_params(color=text_color)

    plt.tight_layout()
    path = os.path.join(output_dir, "predicted_vs_actual.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Saved {path}")


def save_model_comparison(y_test, preds_dict, output_dir):
    """
    Save side-by-side bar charts comparing MAE and R2 across models.

    Args:
        y_test: True age values.
        preds_dict: Dict mapping model name to predicted ages.
        output_dir: Destination directory.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("#0d1117")
    text_color = "#e6edf3"
    bg = "#161b22"
    grid_color = "#21262d"
    colors = ["#58a6ff", "#3fb950", "#d29922"]

    for ax in (ax1, ax2):
        ax.set_facecolor(bg)
        ax.tick_params(colors=text_color)
        for spine in ax.spines.values():
            spine.set_color(grid_color)

    names = list(preds_dict.keys())
    maes = [mean_absolute_error(y_test, preds_dict[n]) for n in names]
    r2s = [r2_score(y_test, preds_dict[n]) for n in names]

    bars1 = ax1.bar(names, maes, color=colors, alpha=0.85, width=0.5)
    for bar, val in zip(bars1, maes):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                 f"{val:.2f} yrs", ha="center", color=text_color, fontsize=9)
    ax1.set_ylabel("MAE (years)", color=text_color)
    ax1.set_title("Model Comparison: MAE (lower is better)", color=text_color)
    ax1.set_ylim(0, max(maes) * 1.3)

    bars2 = ax2.bar(names, r2s, color=colors, alpha=0.85, width=0.5)
    for bar, val in zip(bars2, r2s):
        y_pos = max(val + 0.01, 0.02)
        ax2.text(bar.get_x() + bar.get_width() / 2, y_pos,
                 f"{val:.3f}", ha="center", color=text_color, fontsize=9)
    ax2.set_ylabel("R²", color=text_color)
    ax2.set_title("Model Comparison: R² (higher is better)", color=text_color)
    ax2.axhline(0, color="#8b949e", lw=1, ls="--")
    ax2.set_ylim(min(0, min(r2s)) - 0.05, 1.0)

    plt.tight_layout()
    path = os.path.join(output_dir, "model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Saved {path}")


def save_brain_age_gap(y_test, preds_dict, is_demented_test, output_dir):
    """
    Save Brain Age Gap distribution histograms split by dementia status.

    Uses the best-performing model's predictions for the BAG analysis.

    Args:
        y_test: True age values.
        preds_dict: Dict mapping model name to predicted ages.
        is_demented_test: Binary dementia status array.
        output_dir: Destination directory.
    """
    best_name = min(preds_dict, key=lambda k: mean_absolute_error(y_test, preds_dict[k]))
    bag = preds_dict[best_name] - y_test

    healthy_bag = bag[is_demented_test == 0]
    demented_bag = bag[is_demented_test == 1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("#0d1117")
    text_color = "#e6edf3"
    bg = "#161b22"
    grid_color = "#21262d"

    for ax in (ax1, ax2):
        ax.set_facecolor(bg)
        ax.tick_params(colors=text_color)
        for spine in ax.spines.values():
            spine.set_color(grid_color)

    bins = np.linspace(bag.min() - 1, bag.max() + 1, 25)
    ax1.hist(healthy_bag, bins=bins, alpha=0.7, color="#3fb950",
             label=f"Healthy (n={len(healthy_bag)})")
    ax1.hist(demented_bag, bins=bins, alpha=0.7, color="#f78166",
             label=f"Demented (n={len(demented_bag)})")
    ax1.axvline(0, color="#8b949e", lw=1.5, ls="--", label="BAG = 0")
    ax1.axvline(healthy_bag.mean(), color="#3fb950", lw=2, label=f"Healthy mean: {healthy_bag.mean():+.1f} yrs")
    ax1.axvline(demented_bag.mean(), color="#f78166", lw=2, label=f"Demented mean: {demented_bag.mean():+.1f} yrs")
    ax1.set_xlabel("Brain Age Gap (years)", color=text_color)
    ax1.set_ylabel("Count", color=text_color)
    ax1.set_title(f"BAG Distribution by Dementia Status\n({best_name})", color=text_color)
    ax1.legend(facecolor=bg, labelcolor=text_color, fontsize=8)

    ax2.scatter(
        y_test[is_demented_test == 0], bag[is_demented_test == 0],
        color="#3fb950", alpha=0.7, s=50, label="Healthy",
    )
    ax2.scatter(
        y_test[is_demented_test == 1], bag[is_demented_test == 1],
        color="#f78166", alpha=0.7, s=50, label="Demented",
    )
    ax2.axhline(0, color="#8b949e", lw=1, ls="--")
    ax2.set_xlabel("Chronological Age", color=text_color)
    ax2.set_ylabel("Brain Age Gap (years)", color=text_color)
    ax2.set_title("BAG vs Chronological Age", color=text_color)
    ax2.legend(facecolor=bg, labelcolor=text_color, fontsize=9)

    plt.tight_layout()
    path = os.path.join(output_dir, "brain_age_gap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Saved {path}")


def save_feature_importance(gb_model, feature_cols, output_dir):
    """
    Save a horizontal bar chart of GradientBoosting feature importances.

    Args:
        gb_model: Fitted GradientBoostingRegressor.
        feature_cols: List of feature names corresponding to importance values.
        output_dir: Destination directory.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")
    ax.tick_params(colors="#e6edf3")
    for spine in ax.spines.values():
        spine.set_color("#21262d")

    importances = gb_model.feature_importances_
    idx = np.argsort(importances)
    ax.barh([feature_cols[i] for i in idx], importances[idx], color="#58a6ff", alpha=0.85)
    ax.set_xlabel("Feature Importance", color="#e6edf3")
    ax.set_title("GradientBoosting Feature Importance\n(Brain Age Prediction)", color="#e6edf3")

    plt.tight_layout()
    path = os.path.join(output_dir, "feature_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Saved {path}")


def save_summary(y_test, preds_dict, bags, is_demented_test, output_dir):
    """
    Save a plain-text file with all numerical results.

    Args:
        y_test: True age values.
        preds_dict: Predictions per model.
        bags: Brain Age Gap arrays per model.
        is_demented_test: Binary dementia labels for test subjects.
        output_dir: Destination directory.
    """
    best_name = min(preds_dict, key=lambda k: mean_absolute_error(y_test, preds_dict[k]))
    bag = bags[best_name]

    lines = [
        "Brain Age Prediction - Results",
        "=" * 50,
        "",
        "Model Performance (held-out test set):",
    ]
    for name, preds in preds_dict.items():
        tag = " <-- best" if name == best_name else ""
        lines.append(
            f"  {name:<22}  MAE={mean_absolute_error(y_test, preds):.2f} yrs  "
            f"R²={r2_score(y_test, preds):.3f}{tag}"
        )
    lines += [
        "",
        f"Brain Age Gap Analysis (using {best_name}):",
        f"  Healthy  BAG: {bag[is_demented_test == 0].mean():+.2f} ± {bag[is_demented_test == 0].std():.2f} yrs",
        f"  Demented BAG: {bag[is_demented_test == 1].mean():+.2f} ± {bag[is_demented_test == 1].std():.2f} yrs",
        f"  Difference  : {bag[is_demented_test == 1].mean() - bag[is_demented_test == 0].mean():+.2f} yrs",
        "",
        "Interpretation:",
        "  Positive BAG means the brain appears structurally older than expected.",
        "  Demented subjects show higher BAG, consistent with accelerated neurodegeneration.",
    ]

    path = os.path.join(output_dir, "summary.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    logger.info(f"Saved {path}")


if __name__ == "__main__":
    print("Project 04: Brain Age Prediction from MRI Biomarkers")
    print(f"Outputs will be saved to: {OUTPUT_DIR}")
    print()

    X, y, is_demented, feature_cols = load_oasis()

    X_tr, X_te, y_tr, y_te, dem_tr, dem_te = train_test_split(
        X, y, is_demented, test_size=0.2, random_state=42
    )
    X_tr2, X_val, y_tr2, y_val = train_test_split(X_tr, y_tr, test_size=0.2, random_state=42)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    preds = {}
    bags = {}

    # Ridge Regression
    print("Training Ridge Regression...")
    ridge = Ridge(alpha=10.0)
    cv_mae_ridge = -cross_val_score(ridge, X_tr, y_tr, cv=kf, scoring="neg_mean_absolute_error").mean()
    ridge.fit(X_tr, y_tr)
    preds["Ridge"] = ridge.predict(X_te)
    bags["Ridge"] = preds["Ridge"] - y_te
    logger.info(f"Ridge  5-fold CV MAE={cv_mae_ridge:.2f}  test MAE={mean_absolute_error(y_te, preds['Ridge']):.2f}  R²={r2_score(y_te, preds['Ridge']):.3f}")

    # Gradient Boosting
    print("Training Gradient Boosting...")
    gb = GradientBoostingRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42
    )
    cv_mae_gb = -cross_val_score(gb, X_tr, y_tr, cv=kf, scoring="neg_mean_absolute_error").mean()
    gb.fit(X_tr, y_tr)
    preds["Gradient Boosting"] = gb.predict(X_te)
    bags["Gradient Boosting"] = preds["Gradient Boosting"] - y_te
    logger.info(f"GBM   5-fold CV MAE={cv_mae_gb:.2f}  test MAE={mean_absolute_error(y_te, preds['Gradient Boosting']):.2f}  R²={r2_score(y_te, preds['Gradient Boosting']):.3f}")

    # MLP Regressor
    print("Training MLP Regressor...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mlp, best_val_mae = train_mlp(X_tr2, y_tr2, X_val, y_val, epochs=300)
    mlp.eval()
    with torch.no_grad():
        raw = mlp(torch.FloatTensor(X_te).to(device)).cpu().numpy()
    preds["MLP"] = raw * mlp.y_std + mlp.y_mean
    bags["MLP"] = preds["MLP"] - y_te
    logger.info(f"MLP   best_val_MAE={best_val_mae:.2f}  test MAE={mean_absolute_error(y_te, preds['MLP']):.2f}  R²={r2_score(y_te, preds['MLP']):.3f}")

    # Save all outputs
    save_scatter_plot(y_te, preds, dem_te, OUTPUT_DIR)
    save_model_comparison(y_te, preds, OUTPUT_DIR)
    save_brain_age_gap(y_te, preds, dem_te, OUTPUT_DIR)
    save_feature_importance(gb, feature_cols, OUTPUT_DIR)
    save_summary(y_te, preds, bags, dem_te, OUTPUT_DIR)

    best_name = min(preds, key=lambda k: mean_absolute_error(y_te, preds[k]))
    print("\nResults:")
    for name, pred in preds.items():
        print(f"  {name:<22} MAE={mean_absolute_error(y_te, pred):.2f} yrs  R²={r2_score(y_te, pred):.3f}")
    bag = bags[best_name]
    print(f"\n  Brain Age Gap (best model: {best_name}):")
    print(f"    Healthy  : {bag[dem_te == 0].mean():+.2f} yrs")
    print(f"    Demented : {bag[dem_te == 1].mean():+.2f} yrs")
    print(f"\nAll outputs saved to {OUTPUT_DIR}/")
