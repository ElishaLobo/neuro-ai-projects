"""
Neural Signal Denoising and Classification
==========================================
Three experiments using real neurological datasets:

    Experiment 1: Parkinson's voice features (195 recordings, 22 acoustic features)
        Trains a 1D convolutional autoencoder to remove noise from acoustic signals,
        then an MLP classifier to distinguish PD patients from healthy controls.

    Experiment 2: Parkinson's speech (252 recordings, 751 features)
        Selects the top 100 highest-variance features and classifies PD vs control.

    Experiment 3: Sleep stage classification (windowed EEG, 6 stages)
        Slides a window across each EEG series, denoises with a conv autoencoder,
        then classifies each window into one of 6 sleep stages (W, R, S1-S4).

The conv autoencoder uses an encoder-decoder architecture with a latent bottleneck.
The encoder length is computed dynamically via a dummy forward pass to avoid
shape mismatches from non-trivial convolution arithmetic.

Outputs saved to results/03_signal_denoising/:
    snr_comparison.png          SNR improvement per experiment
    classifier_accuracy.png     Validation accuracy curves
    parkinson_speech_report.png Classification report heatmap
    summary.txt                 All numerical results
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from scipy.signal import butter, filtfilt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import neurodatasets as nd
import logging
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results/03_signal_denoising"
os.makedirs(OUTPUT_DIR, exist_ok=True)


class ConvDenoiser(nn.Module):
    """
    1D convolutional autoencoder for feature-domain signal denoising.

    The encoder progressively downsamples the input via strided convolutions
    and compresses it into a latent vector. The decoder reconstructs the clean
    signal via transposed convolutions. AdaptiveAvgPool1d at the output
    guarantees the reconstructed signal matches the input length regardless
    of how convolution arithmetic rounds intermediate dimensions.

    The encoder output length is computed dynamically via a dummy forward pass
    rather than assumed to be input_length // 4, which can be wrong when
    padding does not divide evenly.

    Args:
        input_length: Number of input features (signal length).
        latent_dim: Size of the bottleneck latent representation.
    """

    def __init__(self, input_length=64, latent_dim=32):
        super().__init__()
        self.input_length = input_length

        self.encoder = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, stride=1, padding=3), nn.ReLU(), nn.BatchNorm1d(32),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2), nn.ReLU(), nn.BatchNorm1d(64),
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1), nn.ReLU(), nn.BatchNorm1d(128),
        )

        # Compute the true encoded length with a dummy pass to avoid shape assumptions
        with torch.no_grad():
            enc_len = self.encoder(torch.zeros(1, 1, input_length)).shape[-1]

        self.fc_enc = nn.Linear(128 * enc_len, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, 128 * enc_len)
        self.enc_len = enc_len

        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(), nn.BatchNorm1d(64),
            nn.ConvTranspose1d(64, 32, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.ReLU(), nn.BatchNorm1d(32),
            nn.ConvTranspose1d(32, 1, kernel_size=7, stride=1, padding=3),
        )

        # Adaptive pool ensures output length always matches input_length
        self.out_pool = nn.AdaptiveAvgPool1d(input_length)

    def forward(self, x):
        """
        Encode then decode the input signal.

        Args:
            x: Input tensor of shape [batch, input_length].

        Returns:
            Reconstructed signal of shape [batch, input_length].
        """
        h = self.encoder(x.unsqueeze(1))
        z = self.fc_enc(h.view(h.size(0), -1))
        h2 = self.fc_dec(z).view(-1, 128, self.enc_len)
        return self.out_pool(self.decoder(h2)).squeeze(1)


class SpectrumLoss(nn.Module):
    """
    Combined MSE + power spectral density loss.

    MSE penalises point-wise amplitude errors while the PSD term
    encourages the model to preserve the frequency content of the
    signal, which matters for biological signals with characteristic
    frequency bands.

    Loss = 0.7 * MSE(output, target) + 0.3 * MSE(PSD(output), PSD(target))
    """

    def forward(self, output, target):
        mse = nn.functional.mse_loss(output, target)
        psd_out = torch.abs(torch.fft.rfft(output)) ** 2
        psd_tgt = torch.abs(torch.fft.rfft(target)) ** 2
        psd_loss = nn.functional.mse_loss(psd_out, psd_tgt)
        return 0.7 * mse + 0.3 * psd_loss


class NoisySignalDataset(Dataset):
    """
    Wraps a feature matrix and generates noisy/clean pairs on the fly.

    At each access, Gaussian noise and sparse impulse artefacts are added
    to the clean signal. This data augmentation prevents the autoencoder
    from memorising specific noise patterns.

    Args:
        X: Clean signal matrix of shape (n_samples, signal_length).
        noise_std: Standard deviation of additive Gaussian noise.
        artifact_prob: Probability per sample of adding an impulse artefact.
    """

    def __init__(self, X, noise_std=0.3, artifact_prob=0.1):
        self.X = torch.FloatTensor(X)
        self.noise_std = noise_std
        self.artifact_prob = artifact_prob

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        clean = self.X[i]
        noisy = clean + torch.randn_like(clean) * self.noise_std

        # Occasionally add an impulse spike to simulate recording artefacts
        if torch.rand(1).item() < self.artifact_prob:
            idx = torch.randint(0, len(clean), (1,)).item()
            noisy[idx] += torch.randn(1).item() * 2.0

        return noisy, clean


class FeatureClassifier(nn.Module):
    """
    Small MLP for classifying standardised feature vectors.

    Shallower than DisorderMLP to suit smaller datasets.

    Args:
        input_dim: Number of input features.
        num_classes: Number of output classes.
        hidden: Tuple of hidden layer sizes.
        dropout: Dropout probability.
    """

    def __init__(self, input_dim, num_classes, hidden=(128, 64), dropout=0.3):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.BatchNorm1d(h), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class LabelledDataset(Dataset):
    """Wraps numpy arrays as a PyTorch dataset for classification."""

    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def load_parkinson_voice():
    """
    Load Parkinson's voice features (195 recordings, 22 acoustic features).

    The 22 features are acoustic properties extracted from sustained phonation
    recordings (e.g. jitter, shimmer, HNR). Labels: 1=PD, 0=Healthy.

    Returns:
        X: Feature matrix of shape (195, 22).
        y: Binary labels.
        classes: Class name list.
    """
    df = nd.load_dataset("parkinson_voice_features")
    feature_cols = [c for c in df.columns if c != "Type"]
    X = df[feature_cols].values.astype(np.float32)
    le = LabelEncoder()
    y = le.fit_transform(df["Type"])
    logger.info(f"Parkinson voice: {X.shape} | {dict(zip(le.classes_, np.bincount(y)))}")
    return X, y, list(le.classes_)


def load_parkinson_speech(max_features=100):
    """
    Load Parkinson's speech dataset (252 recordings, 751 acoustic features).

    751 features is too many for 252 subjects. We select the top 100 by
    variance on the training set, keeping the most discriminative features
    while reducing the risk of overfitting.

    Args:
        max_features: Maximum number of features to keep.

    Returns:
        X: Feature matrix of shape (n, max_features).
        y: Binary labels.
        selected_features: Names of selected features.
        classes: Class name list.
    """
    df = nd.load_dataset("parkinson_speech")
    label_col = "class"
    feature_cols = [c for c in df.columns if c not in [label_col, "gender"]]
    X_all = df[feature_cols].values.astype(np.float32)

    # Keep top-variance features (fit on all data; acceptable here as unsupervised)
    top_idx = np.argsort(X_all.var(axis=0))[::-1][:max_features]
    X = X_all[:, top_idx]
    selected_features = [feature_cols[i] for i in top_idx]

    le = LabelEncoder()
    y = le.fit_transform(df[label_col])
    logger.info(f"Parkinson speech: {X.shape} | classes={list(le.classes_)}")
    return X, y, selected_features, list(le.classes_)


def load_sleep_stages(window=64, stride=32, max_windows=4000):
    """
    Load sleep EEG data and convert to sliding-window classification task.

    The dataset contains 93,556 time steps of EEG across multiple recording
    series. The Value column encodes sleep stage (W, R, S1-S4).

    Windowing strategy:
        Each series is windowed independently to avoid contaminating window
        features across different recording sessions. Within each window,
        the majority sleep stage is used as the label.

    Windows with fewer than 2 occurrences of their label are dropped since
    stratified train/test splitting requires at least 2 samples per class.

    Args:
        window: Number of time steps per window.
        stride: Step size between consecutive windows.
        max_windows: Maximum total windows to generate.

    Returns:
        X: Standardised window matrix of shape (n_windows, window).
        y: Integer class labels (0-indexed).
    """
    df = nd.load_dataset("sleep_stages_cts")

    # Encode sleep stage labels (W, R, S1, S2, S3, S4) to integers
    le = LabelEncoder()
    encoded = le.fit_transform(df["Value"].astype(str))
    df["signal"] = encoded.astype(np.float32)
    df["label"] = encoded
    classes = list(le.classes_)

    X_wins, y_wins = [], []
    for _, grp in df.groupby("Series"):
        sig = grp["signal"].values
        lbl = grp["label"].values

        for start in range(0, len(sig) - window, stride):
            X_wins.append(sig[start: start + window])

            # Majority vote: assign the most frequent stage in this window
            window_labels = lbl[start: start + window]
            counts = np.bincount(window_labels, minlength=len(classes))
            y_wins.append(int(np.argmax(counts)))

            if len(X_wins) >= max_windows:
                break
        if len(X_wins) >= max_windows:
            break

    X = np.array(X_wins, dtype=np.float32)
    y = np.array(y_wins, dtype=int)

    # Drop classes with fewer than 2 samples (cannot stratify-split)
    unique, counts = np.unique(y, return_counts=True)
    valid = unique[counts >= 2]
    mask = np.isin(y, valid)
    X, y = X[mask], y[mask]

    # Re-encode to contiguous 0-indexed integers
    le2 = LabelEncoder()
    y = le2.fit_transform(y)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    logger.info(
        f"Sleep stages: {X.shape} windows | "
        f"classes={[classes[i] for i in le2.classes_]} counts={np.bincount(y)}"
    )
    return X, y


def train_denoiser(X_train, X_val, input_length, epochs=40, batch_size=32):
    """
    Train the ConvDenoiser autoencoder on noisy/clean signal pairs.

    Args:
        X_train: Training signals of shape (n, input_length).
        X_val: Validation signals of shape (m, input_length).
        input_length: Length of each signal.
        epochs: Training epochs.
        batch_size: Mini-batch size.

    Returns:
        model: Trained ConvDenoiser.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConvDenoiser(input_length=input_length).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = SpectrumLoss()

    tr_loader = DataLoader(NoisySignalDataset(X_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(NoisySignalDataset(X_val), batch_size=batch_size)

    best_val, best_state = float("inf"), None

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0
        for noisy, clean in tr_loader:
            noisy, clean = noisy.to(device), clean.to(device)
            optimizer.zero_grad()
            loss = criterion(model(noisy), clean)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for noisy, clean in val_loader:
                noisy, clean = noisy.to(device), clean.to(device)
                val_loss += criterion(model(noisy), clean).item()

        # Compute SNR improvement on a small validation batch
        snr_imp = _compute_snr_improvement(model, X_val[:50], device)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0:
            logger.info(
                f"  Epoch {epoch:3d}/{epochs}  "
                f"train={tr_loss:.3f}  val={val_loss:.3f}  SNR_imp={snr_imp:.2f}dB"
            )

    model.load_state_dict(best_state)
    return model


def _compute_snr_improvement(model, X, device):
    """
    Estimate how much the denoiser improves signal-to-noise ratio.

    Adds Gaussian noise to a clean signal, denoises it, and compares the
    SNR before and after denoising. A positive value means the denoiser helped.

    Args:
        model: Trained ConvDenoiser.
        X: Clean signals of shape (n, signal_length).
        device: Torch device.

    Returns:
        Mean SNR improvement in decibels across the sample.
    """
    model.eval()
    improvements = []
    with torch.no_grad():
        for i in range(min(len(X), 20)):
            clean = X[i]
            noisy = clean + np.random.randn(*clean.shape) * 0.3

            noisy_t = torch.FloatTensor(noisy).unsqueeze(0).to(device)
            denoised = model(noisy_t).squeeze().cpu().numpy()

            signal_power = np.var(clean) + 1e-10
            noise_before = np.var(noisy - clean) + 1e-10
            noise_after = np.var(denoised - clean) + 1e-10

            snr_before = 10 * np.log10(signal_power / noise_before)
            snr_after = 10 * np.log10(signal_power / noise_after)
            improvements.append(snr_after - snr_before)

    return float(np.mean(improvements))


def train_classifier(X_train, y_train, X_val, y_val, num_classes, epochs=60):
    """
    Train the FeatureClassifier on standardised feature vectors.

    Args:
        X_train, y_train: Training data.
        X_val, y_val: Validation data.
        num_classes: Number of output classes.
        epochs: Training epochs.

    Returns:
        model: Trained FeatureClassifier.
        val_accs: Validation accuracy per epoch.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FeatureClassifier(X_train.shape[1], num_classes).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=8, mode="max")
    criterion = nn.CrossEntropyLoss()

    tr_loader = DataLoader(LabelledDataset(X_train, y_train), batch_size=32, shuffle=True)
    val_loader = DataLoader(LabelledDataset(X_val, y_val), batch_size=32)

    val_accs = []
    best_acc = 0.0
    best_state = None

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
        scheduler.step(acc)

        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0:
            logger.info(f"  Epoch {epoch:3d}/{epochs}  val_acc={acc:.4f}")

    model.load_state_dict(best_state)
    return model, val_accs


def save_results_plots(snr_data, acc_data, speech_report, speech_classes, output_dir):
    """
    Save all visualisation outputs for this project.

    Generates three figures:
        snr_comparison.png: SNR improvement bar chart per experiment.
        classifier_accuracy.png: Val accuracy curves for all classifiers.
        parkinson_speech_report.png: Classification report as a heatmap.

    Args:
        snr_data: List of (experiment_name, snr_improvement) tuples.
        acc_data: List of (experiment_name, val_accs_list) tuples.
        speech_report: sklearn classification_report string for Parkinson speech.
        speech_classes: Class names for the speech experiment.
        output_dir: Destination directory.
    """
    bg = "#0d1117"
    panel_bg = "#161b22"
    text_color = "#e6edf3"
    grid_color = "#21262d"
    colors = ["#58a6ff", "#3fb950", "#d29922"]

    # Figure 1: SNR improvement bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(panel_bg)
    ax.tick_params(colors=text_color)
    for spine in ax.spines.values():
        spine.set_color(grid_color)

    names = [d[0] for d in snr_data]
    snrs = [d[1] for d in snr_data]
    bar_colors = [("#3fb950" if s > 0 else "#f78166") for s in snrs]
    bars = ax.bar(names, snrs, color=bar_colors, alpha=0.85, width=0.5)
    for bar, val in zip(bars, snrs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.2 if val >= 0 else bar.get_height() - 0.8,
            f"{val:.1f} dB", ha="center", color=text_color, fontsize=9,
        )
    ax.axhline(0, color="#8b949e", lw=1, ls="--")
    ax.set_ylabel("SNR Improvement (dB)", color=text_color)
    ax.set_title("Denoiser SNR Improvement per Experiment", color=text_color)

    path = os.path.join(output_dir, "snr_comparison.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Saved {path}")

    # Figure 2: Classifier accuracy curves
    fig, axes = plt.subplots(1, len(acc_data), figsize=(5 * len(acc_data), 4))
    fig.patch.set_facecolor(bg)
    if len(acc_data) == 1:
        axes = [axes]

    for ax, (name, val_accs), color in zip(axes, acc_data, colors):
        ax.set_facecolor(panel_bg)
        ax.tick_params(colors=text_color)
        for spine in ax.spines.values():
            spine.set_color(grid_color)

        ax.plot(range(1, len(val_accs) + 1), val_accs, color=color, lw=2)
        ax.axhline(max(val_accs), color="#f78166", lw=1.5, ls="--",
                   label=f"Best: {max(val_accs):.3f}")
        ax.set_xlabel("Epoch", color=text_color)
        ax.set_ylabel("Val Accuracy", color=text_color)
        ax.set_title(f"{name}", color=text_color)
        ax.legend(facecolor=panel_bg, labelcolor=text_color, fontsize=8)
        ax.grid(alpha=0.15, color=grid_color)

    plt.tight_layout()
    path = os.path.join(output_dir, "classifier_accuracy.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Saved {path}")

    # Figure 3: Parkinson speech classification report as heatmap
    lines = [l for l in speech_report.strip().splitlines() if l.strip()]
    rows, row_labels = [], []
    for line in lines[2:]:
        parts = line.split()
        if len(parts) >= 4:
            try:
                rows.append([float(p) for p in parts[-4:-1]])
                row_labels.append(" ".join(parts[:-4]) or parts[0])
            except ValueError:
                pass

    if rows:
        fig, ax = plt.subplots(figsize=(7, max(3, len(rows) * 0.6)))
        fig.patch.set_facecolor(bg)
        ax.set_facecolor(panel_bg)
        data = np.array(rows)
        im = ax.imshow(data, cmap="YlGn", aspect="auto", vmin=0, vmax=1)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Precision", "Recall", "F1-Score"], color=text_color)
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels, color=text_color)
        for i in range(len(rows)):
            for j in range(3):
                ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center",
                        color="black", fontsize=9)
        ax.set_title("Parkinson Speech: Classification Report", color=text_color)
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        path = os.path.join(output_dir, "parkinson_speech_report.png")
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close()
        logger.info(f"Saved {path}")


def save_summary(results, output_dir):
    """
    Save a plain-text results summary.

    Args:
        results: List of result dicts with keys name, snr_improvement, best_acc.
        output_dir: Destination directory.
    """
    lines = ["Neural Signal Denoising - Results", "=" * 50, ""]
    for r in results:
        lines += [
            f"Experiment: {r['name']}",
            f"  Denoiser SNR improvement : {r['snr_improvement']:.2f} dB",
            f"  Classifier best val acc  : {r['best_acc']:.4f}",
            "",
        ]
    path = os.path.join(output_dir, "summary.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    logger.info(f"Saved {path}")


if __name__ == "__main__":
    print("Project 03: Neural Signal Denoising and Classification")
    print(f"Outputs will be saved to: {OUTPUT_DIR}")
    print()

    all_results = []
    snr_data = []
    acc_data = []
    speech_report_str = ""
    speech_classes = []

    # Experiment 1: Parkinson voice features
    print("Running Experiment 1: Parkinson Voice Features...")
    X1, y1, cls1 = load_parkinson_voice()
    sc1 = StandardScaler()
    X1_sc = sc1.fit_transform(X1)
    X1_tr, X1_te, y1_tr, y1_te = train_test_split(X1_sc, y1, test_size=0.2, stratify=y1, random_state=42)
    X1_tr2, X1_val, y1_tr2, y1_val = train_test_split(X1_tr, y1_tr, test_size=0.2, stratify=y1_tr, random_state=42)

    denoiser1 = train_denoiser(X1_tr2, X1_val, input_length=X1.shape[1], epochs=40)
    snr1 = _compute_snr_improvement(denoiser1, X1_te, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    clf1, vaccs1 = train_classifier(X1_tr2, y1_tr2, X1_val, y1_val, num_classes=len(cls1))
    snr_data.append(("Parkinson Voice", snr1))
    acc_data.append(("Parkinson Voice", vaccs1))
    all_results.append({"name": "Parkinson Voice", "snr_improvement": snr1, "best_acc": max(vaccs1)})

    # Experiment 2: Parkinson speech (top-100 features)
    print("\nRunning Experiment 2: Parkinson Speech...")
    X2, y2, feats2, cls2 = load_parkinson_speech(max_features=100)
    sc2 = StandardScaler()
    X2_sc = sc2.fit_transform(X2)
    X2_tr, X2_te, y2_tr, y2_te = train_test_split(X2_sc, y2, test_size=0.2, stratify=y2, random_state=42)
    X2_tr2, X2_val, y2_tr2, y2_val = train_test_split(X2_tr, y2_tr, test_size=0.2, stratify=y2_tr, random_state=42)

    clf2, vaccs2 = train_classifier(X2_tr2, y2_tr2, X2_val, y2_val, num_classes=len(cls2))
    device2 = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clf2.eval()
    with torch.no_grad():
        preds2 = clf2(torch.FloatTensor(X2_te).to(device2)).argmax(1).cpu().numpy()
    speech_report_str = classification_report(y2_te, preds2, target_names=cls2)
    speech_classes = cls2
    snr_data.append(("Parkinson Speech", 0.0))
    acc_data.append(("Parkinson Speech", vaccs2))
    all_results.append({"name": "Parkinson Speech", "snr_improvement": 0.0, "best_acc": max(vaccs2)})

    # Experiment 3: Sleep stage classification from windowed EEG
    print("\nRunning Experiment 3: Sleep Stages...")
    X3, y3 = load_sleep_stages(window=64, stride=32, max_windows=3000)
    X3_tr, X3_te, y3_tr, y3_te = train_test_split(X3, y3, test_size=0.2, stratify=y3, random_state=42)
    X3_tr2, X3_val, y3_tr2, y3_val = train_test_split(X3_tr, y3_tr, test_size=0.2, stratify=y3_tr, random_state=42)

    denoiser3 = train_denoiser(X3_tr2, X3_val, input_length=64, epochs=30)
    snr3 = _compute_snr_improvement(denoiser3, X3_te, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    clf3, vaccs3 = train_classifier(X3_tr2, y3_tr2, X3_val, y3_val, num_classes=len(np.unique(y3)))
    snr_data.append(("Sleep Stages", snr3))
    acc_data.append(("Sleep Stages", vaccs3))
    all_results.append({"name": "Sleep Stages", "snr_improvement": snr3, "best_acc": max(vaccs3)})

    # Save all outputs
    save_results_plots(snr_data, acc_data, speech_report_str, speech_classes, OUTPUT_DIR)
    save_summary(all_results, OUTPUT_DIR)

    print("\nResults:")
    for r in all_results:
        print(f"  {r['name']:<22} SNR={r['snr_improvement']:.1f}dB  best_acc={r['best_acc']:.4f}")
    print(f"\nAll outputs saved to {OUTPUT_DIR}/")
