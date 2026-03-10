"""
Brain Connectivity Analysis using Graph Neural Networks
=======================================================
Two experiments using real neuroimaging datasets:

    Experiment 1: OASIS longitudinal MRI (150 subjects)
        Graph Neural Network classifying dementia (CDR > 0) from MRI biomarkers.
        GNN is appropriate here because we have enough subjects to learn
        graph-level representations.

    Experiment 2: Frontal lobe EEG connectivity (48 subjects, ADHD vs Control)
        Classical ML with 5-fold cross-validation. A GNN is not used because
        48 subjects is far too few to train a graph classifier reliably. A single
        80/20 split gives only 10 test samples, making accuracy estimates
        meaningless. 5-fold CV gives stable estimates on small datasets.

Outputs saved to results/01_brain_gnn/:
    training_curves.png   Loss and accuracy over training epochs
    adhd_cv_results.png   Cross-validation comparison of classical models
    summary.txt           Numerical results for all experiments
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import neurodatasets as nd
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results/01_brain_gnn"
os.makedirs(OUTPUT_DIR, exist_ok=True)


class BrainGNN(nn.Module):
    """
    Graph Neural Network for brain connectivity classification.

    Architecture: three GCN layers compress node representations, a GAT
    attention layer learns which nodes are diagnostically relevant, then
    global mean pooling produces a fixed-size graph embedding for classification.

    Args:
        num_features: Number of input features per graph node.
        hidden_dim: Hidden dimension size for GCN layers.
        num_classes: Number of output classes.
        dropout: Dropout probability applied during training.
    """

    def __init__(self, num_features, hidden_dim=64, num_classes=2, dropout=0.3):
        super().__init__()
        self.dropout = dropout

        self.conv1 = GCNConv(num_features, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.conv3 = GCNConv(hidden_dim, 32)
        self.attention = GATConv(32, 32, heads=4, concat=False)

        self.classifier = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(16, num_classes),
        )

    def forward(self, x, edge_index, batch):
        """
        Forward pass: message passing then graph-level pooling.

        Args:
            x: Node feature matrix [num_nodes, num_features].
            edge_index: Graph connectivity tensor [2, num_edges].
            batch: Maps each node to its graph index in the batch.

        Returns:
            Class logits of shape [batch_size, num_classes].
        """
        h = F.relu(self.conv1(x, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)

        h = F.relu(self.conv2(h, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)

        h = F.relu(self.conv3(h, edge_index))

        # GAT attention learns which brain features are most relevant
        h = self.attention(h, edge_index)

        # Aggregate all node embeddings into one graph-level vector
        h = global_mean_pool(h, batch)

        return self.classifier(h)


def load_oasis_graphs(threshold=0.2):
    """
    Load OASIS MRI data and convert each subject to a graph.

    Graph construction:
        Nodes represent the 7 MRI biomarker features per subject.
        Edges connect pairs of feature-nodes whose scaled product exceeds
        the threshold, encoding feature interactions as graph structure.
        Labels are 1 for CDR > 0 (cognitively impaired) and 0 for healthy.

    Only the first visit per subject is used to prevent data leakage.

    Args:
        threshold: Minimum absolute feature product to create an edge.

    Returns:
        graphs: List of PyG Data objects, one per subject.
        y: Binary label array (1 = demented, 0 = healthy).
    """
    df = (
        nd.load_dataset("oasis_longitudinal_mri")
        .sort_values("Visit")
        .groupby("Subject.ID")
        .first()
        .reset_index()
        .dropna(subset=["CDR"])
    )

    feat_cols = ["Age", "EDUC", "SES", "MMSE", "eTIV", "nWBV", "ASF"]
    df[feat_cols] = df[feat_cols].fillna(df[feat_cols].median())

    scaler = StandardScaler()
    X = scaler.fit_transform(df[feat_cols].values)
    y = (df["CDR"].values > 0).astype(int)

    graphs = []
    for i in range(len(X)):
        node_feats = X[i].reshape(-1, 1).astype(np.float32)
        n = len(node_feats)

        edge_list, edge_weights = [], []
        for r in range(n):
            for c in range(r + 1, n):
                w = float(X[i, r] * X[i, c])
                if abs(w) > threshold:
                    edge_list += [[r, c], [c, r]]
                    edge_weights += [w, w]

        if edge_list:
            ei = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
            ea = torch.tensor(edge_weights, dtype=torch.float)
        else:
            ei = torch.zeros((2, 0), dtype=torch.long)
            ea = torch.zeros(0, dtype=torch.float)

        graphs.append(
            Data(
                x=torch.tensor(node_feats),
                edge_index=ei,
                edge_attr=ea,
                y=torch.tensor([y[i]], dtype=torch.long),
            )
        )

    logger.info(f"OASIS: {len(graphs)} graphs | demented={y.sum()}  healthy={(1 - y).sum()}")
    return graphs, y


def train_gnn(model, train_loader, test_loader, epochs=80, lr=0.001):
    """
    Train the GNN classifier and record per-epoch metrics.

    Uses Adam with weight decay for regularisation and ReduceLROnPlateau
    to lower the learning rate when test accuracy stops improving.

    Args:
        model: BrainGNN instance.
        train_loader: DataLoader for training graphs.
        test_loader: DataLoader for test/validation graphs.
        epochs: Total training epochs.
        lr: Initial learning rate.

    Returns:
        train_losses: Mean cross-entropy loss per epoch.
        test_accs: Test accuracy per epoch.
        best_acc: Highest test accuracy seen during training.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, mode="max")

    train_losses, test_accs = [], []
    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch.x, batch.edge_index, batch.batch), batch.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device)
                pred = model(batch.x, batch.edge_index, batch.batch).argmax(1)
                correct += (pred == batch.y).sum().item()
                total += batch.y.size(0)

        acc = correct / total
        avg_loss = total_loss / len(train_loader)
        best_acc = max(best_acc, acc)
        train_losses.append(avg_loss)
        test_accs.append(acc)
        scheduler.step(acc)

        if epoch % 10 == 0:
            logger.info(f"Epoch {epoch:3d}/{epochs}  loss={avg_loss:.4f}  acc={acc:.4f}")

    return train_losses, test_accs, best_acc


def run_oasis_experiment():
    """
    Run Experiment 1: dementia detection on OASIS MRI using GNN.

    Returns:
        train_losses, test_accs, best_acc, baseline accuracy.
    """
    logger.info("Starting Experiment 1: OASIS GNN")

    graphs, y = load_oasis_graphs()
    idx = np.arange(len(graphs))
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=42)

    train_loader = DataLoader([graphs[i] for i in tr_idx], batch_size=16, shuffle=True)
    test_loader = DataLoader([graphs[i] for i in te_idx], batch_size=16)

    model = BrainGNN(num_features=1, num_classes=2, hidden_dim=64)
    train_losses, test_accs, best_acc = train_gnn(model, train_loader, test_loader, epochs=80)

    baseline = max(y.mean(), 1 - y.mean())
    return train_losses, test_accs, best_acc, float(baseline)


def load_adhd_flat():
    """
    Load ADHD EEG connectivity data as a flat feature matrix.

    The 378 pairwise EEG connectivity values per subject are used directly
    as features. No graph construction is performed because with only 48
    subjects a GNN cannot generalise.

    Returns:
        X: Feature matrix of shape (48, 378).
        y: Binary labels (1=ADHD, 0=Control).
    """
    df = nd.load_dataset("frontal_lobe_adhd")
    le = LabelEncoder()
    y = le.fit_transform(df["Group"])

    conn_cols = [c for c in df.columns if c not in ["Group", "Sex", "Age"]]
    X = df[conn_cols].fillna(0).values.astype(np.float32)

    logger.info(f"ADHD EEG: {X.shape} | ADHD={y.sum()}  Control={(1 - y).sum()}")
    return X, y


def run_adhd_experiment():
    """
    Run Experiment 2: ADHD classification with classical ML and 5-fold CV.

    Returns:
        cv_results: Dict mapping model name to (mean_cv_acc, std_cv_acc).
        best_name: Name of the best-performing model by CV accuracy.
        best_score: Mean CV accuracy of the best model.
        holdout_report: Classification report string from the hold-out test set.
    """
    logger.info("Starting Experiment 2: ADHD classical ML")

    X, y = load_adhd_flat()
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)

    classifiers = {
        "Random Forest": RandomForestClassifier(
            n_estimators=500, max_features="sqrt",
            class_weight="balanced", random_state=42,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42
        ),
        "SVM (RBF)": SVC(
            kernel="rbf", C=1.0, class_weight="balanced",
            probability=True, random_state=42,
        ),
        "Logistic Regression": LogisticRegression(
            C=0.1, class_weight="balanced", max_iter=2000, random_state=42
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = {}
    best_score, best_name = 0.0, ""

    for name, clf in classifiers.items():
        scores = cross_val_score(clf, X_sc, y, cv=cv, scoring="accuracy")
        cv_results[name] = (scores.mean(), scores.std())
        if scores.mean() > best_score:
            best_score, best_name = scores.mean(), name

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sc, y, test_size=0.2, stratify=y, random_state=42
    )
    classifiers[best_name].fit(X_tr, y_tr)
    holdout_report = classification_report(
        y_te, classifiers[best_name].predict(X_te), target_names=["Control", "ADHD"]
    )

    return cv_results, best_name, best_score, holdout_report


def save_training_curves(train_losses, test_accs, output_dir):
    """
    Save a two-panel figure showing GNN training loss and test accuracy.

    Args:
        train_losses: Per-epoch mean training losses.
        test_accs: Per-epoch test accuracies.
        output_dir: Destination directory.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("#0d1117")
    bg, text_color, grid_color = "#161b22", "#e6edf3", "#21262d"

    for ax in (ax1, ax2):
        ax.set_facecolor(bg)
        ax.tick_params(colors=text_color)
        for spine in ax.spines.values():
            spine.set_color(grid_color)

    epochs = range(1, len(train_losses) + 1)

    ax1.plot(epochs, train_losses, color="#58a6ff", lw=2)
    ax1.set_xlabel("Epoch", color=text_color)
    ax1.set_ylabel("Cross-Entropy Loss", color=text_color)
    ax1.set_title("OASIS GNN: Training Loss", color=text_color)
    ax1.grid(alpha=0.15, color=grid_color)

    ax2.plot(epochs, test_accs, color="#3fb950", lw=2)
    ax2.axhline(max(test_accs), color="#f78166", lw=1.5, ls="--",
                label=f"Best: {max(test_accs):.3f}")
    ax2.set_xlabel("Epoch", color=text_color)
    ax2.set_ylabel("Accuracy", color=text_color)
    ax2.set_title("OASIS GNN: Test Accuracy", color=text_color)
    ax2.legend(facecolor=bg, labelcolor=text_color)
    ax2.grid(alpha=0.15, color=grid_color)

    plt.tight_layout()
    path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Saved {path}")


def save_adhd_cv_plot(cv_results, output_dir):
    """
    Save a bar chart of 5-fold CV accuracy with error bars for each classifier.

    Args:
        cv_results: Dict mapping model name to (mean_acc, std_acc).
        output_dir: Destination directory.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")
    ax.tick_params(colors="#e6edf3")
    for spine in ax.spines.values():
        spine.set_color("#21262d")

    names = list(cv_results.keys())
    means = [cv_results[n][0] for n in names]
    stds = [cv_results[n][1] for n in names]

    colors = ["#58a6ff", "#3fb950", "#d29922", "#f78166"]
    bars = ax.bar(
        names, means, yerr=stds, color=colors, alpha=0.85, width=0.5,
        capsize=5, error_kw={"ecolor": "#e6edf3", "lw": 1.5},
    )
    for bar, mean in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
            f"{mean:.3f}", ha="center", va="bottom", color="#e6edf3", fontsize=9,
        )

    ax.set_ylim(0, 1.0)
    ax.set_ylabel("5-Fold CV Accuracy", color="#e6edf3")
    ax.set_title("ADHD Classification: Model Comparison (n=48, 5-Fold CV)", color="#e6edf3")
    ax.axhline(0.5, color="#8b949e", lw=1, ls="--", label="Chance baseline")
    ax.legend(facecolor="#161b22", labelcolor="#e6edf3")

    plt.tight_layout()
    path = os.path.join(output_dir, "adhd_cv_results.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Saved {path}")


def save_summary(oasis_best, oasis_baseline, cv_results, adhd_best, adhd_report, output_dir):
    """
    Save a plain-text file with all numerical results.

    Args:
        oasis_best: Best OASIS GNN test accuracy.
        oasis_baseline: Majority-class baseline for OASIS.
        cv_results: ADHD CV results dict.
        adhd_best: Name of best ADHD model.
        adhd_report: Hold-out classification report string.
        output_dir: Destination directory.
    """
    lines = [
        "Brain Connectivity Analysis - Results",
        "=" * 50,
        "",
        "Experiment 1: OASIS Dementia Detection (GNN)",
        f"  Best test accuracy : {oasis_best:.4f}",
        f"  Majority baseline  : {oasis_baseline:.4f}",
        f"  Improvement        : +{oasis_best - oasis_baseline:.4f}",
        "",
        "Experiment 2: ADHD EEG Classification (5-Fold CV, n=48)",
    ]
    for name, (mean, std) in cv_results.items():
        tag = " <-- best" if name == adhd_best else ""
        lines.append(f"  {name:<22}: {mean:.4f} +/- {std:.4f}{tag}")
    lines += ["", "Hold-out test set report (best model):", holdout_report if 'holdout_report' in dir() else adhd_report]

    path = os.path.join(output_dir, "summary.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    logger.info(f"Saved {path}")


if __name__ == "__main__":
    print("Project 01: Brain Connectivity Analysis")
    print(f"Outputs will be saved to: {OUTPUT_DIR}")
    print()

    print("Running Experiment 1: OASIS GNN (dementia detection)...")
    train_losses, test_accs, oasis_best, oasis_baseline = run_oasis_experiment()
    save_training_curves(train_losses, test_accs, OUTPUT_DIR)

    print("\nRunning Experiment 2: ADHD EEG classical ML...")
    cv_results, adhd_best, adhd_best_score, adhd_report = run_adhd_experiment()
    save_adhd_cv_plot(cv_results, OUTPUT_DIR)

    save_summary(oasis_best, oasis_baseline, cv_results, adhd_best, adhd_report, OUTPUT_DIR)

    print("\nResults:")
    print(f"  OASIS GNN best accuracy : {oasis_best:.4f}  (baseline: {oasis_baseline:.4f})")
    print(f"  ADHD best CV accuracy   : {adhd_best_score:.4f}  ({adhd_best})")
    print(f"\nAll outputs saved to {OUTPUT_DIR}/")
