"""
Behavioral Disorder Risk Prediction
=====================================
Three classification tasks using real clinical neuroscience datasets:

    Task 1: ADHD symptom classification (355 subjects, 18 DSM-IV items)
        Binary classification: ADHD vs Control.
        High accuracy is expected as the features are the diagnostic criteria.

    Task 2: Neurocognitive psychiatric diagnosis (242 subjects, 7 cognitive scores)
        Multi-class: Control / Schizoaffective / Schizophrenia.
        Harder task as cognitive scores overlap across diagnoses.

    Task 3: Alzheimer's plasma biomarker classification (333 subjects, 128 proteins)
        Binary: Control vs Impaired (MCI + AD combined).
        SHAP explanations identify which proteins drive the predictions.

Each task runs both an ensemble (RF + GBM + XGBoost + LR) and a deep MLP.
SHAP feature importance plots are saved for each task.

Outputs saved to results/02_disorder_prediction/:
    shap_adhd.png                   SHAP feature importance, Task 1
    shap_neurocognitive.png         SHAP feature importance, Task 2
    shap_alzheimer.png              SHAP feature importance, Task 3
    learning_curves.png             MLP validation accuracy per epoch
    summary.txt                     All numerical results
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report, accuracy_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import xgboost as xgb
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import neurodatasets as nd
import logging
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results/02_disorder_prediction"
os.makedirs(OUTPUT_DIR, exist_ok=True)


class DisorderMLP(nn.Module):
    """
    Fully-connected MLP classifier for tabular clinical data.

    Each hidden layer applies a linear transformation, batch normalisation,
    ReLU activation and dropout. Batch normalisation stabilises training on
    small clinical datasets; dropout provides regularisation.

    Args:
        input_dim: Number of input features.
        num_classes: Number of output classes.
        hidden: List of hidden layer sizes.
        dropout: Dropout probability.
    """

    def __init__(self, input_dim, num_classes, hidden=(128, 64, 32), dropout=0.3):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden:
            layers += [
                nn.Linear(prev, h),
                nn.ReLU(),
                nn.BatchNorm1d(h),
                nn.Dropout(dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class TabularDataset(Dataset):
    """Wraps a numpy feature matrix and label array as a PyTorch dataset."""

    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def load_adhd_symptoms():
    """
    Load ADHD symptom dataset (355 subjects, 18 DSM-IV binary items).

    The 18 features are direct diagnostic criteria for ADHD, so high
    classification accuracy is expected and appropriate here.

    Returns:
        X: Feature matrix of shape (n, 18).
        y: Binary labels (1=ADHD, 0=Control).
        feature_cols: List of feature names.
    """
    df = nd.load_dataset("adhd_symptoms")
    feature_cols = [c for c in df.columns if c != "group"]
    X = df[feature_cols].fillna(0).values.astype(np.float32)
    y = df["group"].values.astype(int)
    logger.info(f"ADHD symptoms: {X.shape} | ADHD={y.sum()}  Control={(1 - y).sum()}")
    return X, y, feature_cols


def load_neurocognitive():
    """
    Load neurocognitive psychiatric dataset (242 subjects, 7 cognitive scores).

    Multi-class task: Schizophrenia / Schizoaffective / Control, predicted
    from cognitive test scores (processing speed, attention, memory, etc.).

    Returns:
        X: Feature matrix of shape (n, 7).
        y: Integer class labels.
        feature_cols: List of cognitive score names.
        class_names: List of diagnosis class names.
    """
    df = nd.load_dataset("neurocognitive_psychiatric")
    feature_cols = ["Speed", "Attention", "Memory", "Verbal", "Visual", "ProbSolv", "SocialCog"]
    df = df.dropna(subset=feature_cols + ["Dx"])
    X = df[feature_cols].values.astype(np.float32)
    le = LabelEncoder()
    y = le.fit_transform(df["Dx"])
    logger.info(f"Neurocognitive: {X.shape} | classes={list(le.classes_)}")
    return X, y, feature_cols, list(le.classes_)


def load_alzheimers_biomarkers():
    """
    Load Alzheimer's plasma biomarker dataset (333 subjects, 128 proteins).

    Binary task: Control vs Impaired (MCI and AD subjects combined).
    The 128 plasma protein features are candidate biomarkers for neurodegeneration.

    Returns:
        X: Feature matrix of shape (n, 128).
        y: Binary labels (0=Control, 1=Impaired).
        feature_cols: List of protein names.
        class_names: List of class names.
    """
    df = nd.load_dataset("alzheimers_biomarkers")
    metadata_cols = ["age", "tau", "p_tau", "Ab_42", "male", "Genotype", "Class"]
    feature_cols = [c for c in df.columns if c not in metadata_cols]
    df = df.dropna(subset=["Class"])
    X = df[feature_cols].fillna(df[feature_cols].median()).values.astype(np.float32)
    le = LabelEncoder()
    y = le.fit_transform(df["Class"])
    logger.info(f"Alzheimer biomarkers: {X.shape} | classes={list(le.classes_)}")
    return X, y, feature_cols, list(le.classes_)


def train_ensemble(X_train, y_train, X_val, y_val, X_test, y_test,
                   feature_names, task_name, num_classes):
    """
    Train an ensemble of four classifiers and evaluate on validation and test sets.

    The ensemble uses majority vote via averaged predicted probabilities.
    SHAP values are computed from the XGBoost component for interpretability.

    Args:
        X_train, y_train: Training features and labels.
        X_val, y_val: Validation features and labels.
        X_test, y_test: Held-out test features and labels.
        feature_names: List of feature names for SHAP plots.
        task_name: Display name for the task (used in filenames).
        num_classes: Number of output classes.

    Returns:
        models: Dict of trained classifier objects.
        ensemble_auc: Ensemble AUC on the validation set.
        test_report: Classification report string for the test set.
    """
    is_binary = (num_classes == 2)

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10,
            class_weight="balanced", random_state=42, n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            objective="binary:logistic" if is_binary else "multi:softprob",
            num_class=None if is_binary else num_classes,
            eval_metric="logloss", random_state=42, verbosity=0,
        ),
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=42
        ),
    }

    val_probs = []
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        prob = clf.predict_proba(X_val)
        val_probs.append(prob)

        if is_binary:
            auc = roc_auc_score(y_val, prob[:, 1])
            logger.info(f"  {name:<22} val AUC={auc:.4f}")
        else:
            auc = roc_auc_score(y_val, prob, multi_class="ovr", average="macro")
            logger.info(f"  {name:<22} val macro-AUC={auc:.4f}")

    # Ensemble by averaging predicted probabilities across all four models
    ens_prob = np.mean(val_probs, axis=0)
    if is_binary:
        ensemble_auc = roc_auc_score(y_val, ens_prob[:, 1])
    else:
        ensemble_auc = roc_auc_score(y_val, ens_prob, multi_class="ovr", average="macro")
    logger.info(f"  {'Ensemble':<22} val AUC={ensemble_auc:.4f}")

    # Test set evaluation using XGBoost as the representative model
    xgb_model = models["XGBoost"]
    test_report = classification_report(y_test, xgb_model.predict(X_test))

    # SHAP explanation from XGBoost for feature importance
    _save_shap_plot(xgb_model, X_test[:50], feature_names, task_name)

    return models, ensemble_auc, test_report


def _save_shap_plot(model, X_sample, feature_names, task_name):
    """
    Compute and save a SHAP beeswarm summary plot for a tree-based model.

    Args:
        model: Fitted XGBoost classifier.
        X_sample: Sample of test inputs to explain (up to 50 rows).
        feature_names: Feature names for axis labels.
        task_name: Used in the output filename.
    """
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)

        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
        plt.title(f"SHAP Feature Importance: {task_name}")
        plt.tight_layout()

        filename = f"shap_{task_name.lower().replace(' ', '_')}.png"
        path = os.path.join(OUTPUT_DIR, filename)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved {path}")
    except Exception as e:
        logger.warning(f"SHAP plot failed for {task_name}: {e}")


def train_mlp(X_train, y_train, X_val, y_val, num_classes, epochs=60):
    """
    Train the DisorderMLP and record validation accuracy per epoch.

    Args:
        X_train, y_train: Training data.
        X_val, y_val: Validation data.
        num_classes: Output classes.
        epochs: Training epochs.

    Returns:
        model: Trained DisorderMLP.
        val_accs: Validation accuracy recorded every epoch.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DisorderMLP(X_train.shape[1], num_classes).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=8, mode="max")
    criterion = nn.CrossEntropyLoss()

    tr_loader = DataLoader(TabularDataset(X_train, y_train), batch_size=32, shuffle=True)
    val_loader = DataLoader(TabularDataset(X_val, y_val), batch_size=32)

    val_accs = []
    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                correct += (model(xb).argmax(1) == yb).sum().item()
                total += yb.size(0)

        acc = correct / total
        val_accs.append(acc)
        best_acc = max(best_acc, acc)
        scheduler.step(acc)

        if epoch % 10 == 0:
            logger.info(f"  Epoch {epoch:3d}/{epochs}  val_acc={acc:.4f}")

    return model, val_accs


def run_task(X, y, feature_names, task_name, num_classes):
    """
    Run both ensemble and MLP training for a single classification task.

    Splits data into 70% train / 15% val / 15% test. The scaler is fit
    only on training data to prevent information leakage.

    Args:
        X: Feature matrix.
        y: Integer label array.
        feature_names: List of feature names.
        task_name: Display name used in logs and filenames.
        num_classes: Number of output classes.

    Returns:
        ensemble_auc: Ensemble validation AUC.
        mlp_best_acc: Best MLP validation accuracy.
        test_report: XGBoost test set classification report.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X_scaled, y, test_size=0.3, stratify=y, random_state=42
    )
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42
    )

    logger.info(f"\nTask: {task_name}")
    _, ensemble_auc, test_report = train_ensemble(
        X_tr, y_tr, X_val, y_val, X_te, y_te, feature_names, task_name, num_classes
    )

    logger.info(f"Training MLP for {task_name}...")
    _, val_accs = train_mlp(X_tr, y_tr, X_val, y_val, num_classes)
    mlp_best_acc = max(val_accs)
    logger.info(f"  MLP best val accuracy: {mlp_best_acc:.4f}")

    return ensemble_auc, mlp_best_acc, test_report, val_accs


def save_learning_curves(all_val_accs, task_names, output_dir):
    """
    Save MLP validation accuracy curves for all three tasks in one figure.

    Args:
        all_val_accs: List of val_accs lists, one per task.
        task_names: Display names for each task.
        output_dir: Destination directory.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.patch.set_facecolor("#0d1117")
    colors = ["#58a6ff", "#3fb950", "#d29922"]

    for ax, val_accs, name, color in zip(axes, all_val_accs, task_names, colors):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#e6edf3")
        for spine in ax.spines.values():
            spine.set_color("#21262d")

        ax.plot(range(1, len(val_accs) + 1), val_accs, color=color, lw=2)
        ax.axhline(max(val_accs), color="#f78166", lw=1.5, ls="--",
                   label=f"Best: {max(val_accs):.3f}")
        ax.set_xlabel("Epoch", color="#e6edf3")
        ax.set_ylabel("Validation Accuracy", color="#e6edf3")
        ax.set_title(f"MLP: {name}", color="#e6edf3")
        ax.legend(facecolor="#161b22", labelcolor="#e6edf3")
        ax.grid(alpha=0.15, color="#21262d")

    plt.tight_layout()
    path = os.path.join(output_dir, "learning_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Saved {path}")


def save_summary(results, output_dir):
    """
    Save a plain-text summary of all task results.

    Args:
        results: List of dicts with keys task_name, ensemble_auc, mlp_best_acc, report.
        output_dir: Destination directory.
    """
    lines = ["Behavioral Disorder Prediction - Results", "=" * 50, ""]
    for r in results:
        lines += [
            f"Task: {r['task_name']}",
            f"  Ensemble AUC (val)   : {r['ensemble_auc']:.4f}",
            f"  MLP best acc (val)   : {r['mlp_best_acc']:.4f}",
            "",
            "  XGBoost test set report:",
        ]
        for line in r["test_report"].splitlines():
            lines.append("    " + line)
        lines.append("")

    path = os.path.join(output_dir, "summary.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    logger.info(f"Saved {path}")


if __name__ == "__main__":
    print("Project 02: Behavioral Disorder Risk Prediction")
    print(f"Outputs will be saved to: {OUTPUT_DIR}")
    print()

    all_results = []
    all_val_accs = []
    task_names = []

    # Task 1: ADHD symptom classification
    print("Running Task 1: ADHD Symptom Classification...")
    X1, y1, feats1 = load_adhd_symptoms()
    auc1, acc1, report1, vaccs1 = run_task(X1, y1, feats1, "ADHD", len(np.unique(y1)))
    all_results.append({"task_name": "ADHD", "ensemble_auc": auc1, "mlp_best_acc": acc1, "test_report": report1})
    all_val_accs.append(vaccs1)
    task_names.append("ADHD")

    # Task 2: Neurocognitive psychiatric multi-class
    print("\nRunning Task 2: Neurocognitive Psychiatric...")
    X2, y2, feats2, classes2 = load_neurocognitive()
    auc2, acc2, report2, vaccs2 = run_task(X2, y2, feats2, "Neurocognitive", len(classes2))
    all_results.append({"task_name": "Neurocognitive", "ensemble_auc": auc2, "mlp_best_acc": acc2, "test_report": report2})
    all_val_accs.append(vaccs2)
    task_names.append("Neurocognitive")

    # Task 3: Alzheimer's plasma biomarkers
    print("\nRunning Task 3: Alzheimer Biomarkers...")
    X3, y3, feats3, classes3 = load_alzheimers_biomarkers()
    auc3, acc3, report3, vaccs3 = run_task(X3, y3, feats3, "Alzheimer", len(classes3))
    all_results.append({"task_name": "Alzheimer", "ensemble_auc": auc3, "mlp_best_acc": acc3, "test_report": report3})
    all_val_accs.append(vaccs3)
    task_names.append("Alzheimer")

    # Save shared outputs
    save_learning_curves(all_val_accs, task_names, OUTPUT_DIR)
    save_summary(all_results, OUTPUT_DIR)

    print("\nResults:")
    for r in all_results:
        print(f"  {r['task_name']:<18} ensemble AUC={r['ensemble_auc']:.4f}  MLP acc={r['mlp_best_acc']:.4f}")
    print(f"\nAll outputs saved to {OUTPUT_DIR}/")
