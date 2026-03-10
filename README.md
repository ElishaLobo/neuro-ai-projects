# Neuro-AI Projects

A portfolio of computational neuroscience and machine learning projects built on real clinical datasets. Each project tackles a different problem in neuroimaging, disorder prediction, signal processing, or biological simulation.

**Live portfolio:** https://ElishaLobo.github.io/neuro-ai-projects

---

## Projects

| # | Project | Dataset | Method | Result |
|---|---------|---------|--------|--------|
| 01 | [Brain Connectivity Analysis](projects/01_graph_neural_brain/) | OASIS MRI, Frontal ADHD EEG | GNN (GCN + GAT), Classical ML | 80% dementia detection, 69% ADHD CV |
| 02 | [Behavioral Disorder Prediction](projects/02_behavioral_disorder_prediction/) | ADHD symptoms, Neurocognitive, Alzheimer biomarkers | Ensemble + MLP + SHAP | 98% ADHD, 95% AUC Alzheimer |
| 03 | [Neural Signal Denoising](projects/03_neural_signal_denoising/) | Parkinson voice/speech, Sleep EEG | Conv Autoencoder + MLP | 91% Parkinson, 90% sleep stages |
| 04 | [Brain Age Prediction](projects/04_brain_age_prediction/) | OASIS MRI | Ridge, GradientBoosting, MLP | MAE 5.1 yrs, demented brains +2.76 yr BAG vs healthy |
| 05 | [STDP Plasticity Simulator](projects/05_stdp_plasticity_simulator/) | Simulated (from scratch) | LIF neurons, Poisson spikes, STDP | 2.8x specialisation, correlated synapses 1.0 vs uncorrelated 0.35 |

All datasets are loaded automatically via the [neurodatasets](https://github.com/neurodatasets/neurodatasets) package. Project 05 uses no external data.

---

## Project Details

### 01 — Brain Connectivity Analysis
Experiment 1 uses the OASIS longitudinal MRI dataset to detect dementia using a Graph Neural Network. Each subject becomes a graph where nodes are MRI biomarkers and edges encode feature correlations. A GCN + GAT architecture learns graph-level representations for binary classification.

Experiment 2 classifies ADHD vs Control from frontal lobe EEG connectivity (48 subjects). Because 48 subjects is too few for a GNN, classical ML with 5-fold cross-validation is used instead. This demonstrates choosing the right tool for the data size.

### 02 — Behavioral Disorder Prediction
Three classification tasks on real clinical data. Each task runs an ensemble of Random Forest, Gradient Boosting, XGBoost and Logistic Regression alongside a deep MLP. SHAP values from XGBoost identify which features drive each prediction.

### 03 — Neural Signal Denoising
A 1D convolutional autoencoder with a spectral loss function (MSE + PSD) denoises acoustic and EEG feature vectors. An MLP classifier is then trained on the denoised representations. The sleep stage experiment windows 93k EEG time steps into 2800+ labelled segments across 6 sleep stages.

### 04 — Brain Age Prediction
Predicts chronological age from six MRI biomarkers (nWBV, eTIV, ASF, MMSE, EDUC, SES) and computes the Brain Age Gap (BAG = predicted age - actual age). A positive BAG indicates the brain appears structurally older than expected. The analysis shows demented subjects have a systematically higher BAG, consistent with accelerated neurodegeneration in Alzheimer's disease.

### 05 — STDP Plasticity Simulator
A from-scratch simulation of spike-timing-dependent plasticity using Leaky Integrate-and-Fire neurons and Poisson spike trains. Four experiments demonstrate: the STDP learning window, single synapse weight evolution, competitive specialisation across a 10-input network, and pattern selectivity learning. No external libraries beyond NumPy and Matplotlib.

---

## Installation

```bash
git clone https://github.com/ElishaLobo/neuro-ai-projects.git
cd neuro-ai-projects
python -m venv .venv
source .venv/bin/activate        # Mac/Linux
# .venv\Scripts\activate         # Windows
pip install -r requirements.txt
```

PyTorch Geometric requires a separate install step:

```bash
pip install torch-geometric
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.0.0+cpu.html
```

Check your torch version first if the above fails:

```bash
python -c "import torch; print(torch.__version__)"
```

---

## Running the Projects

Each script saves all outputs (plots and a summary.txt) to a `results/` subfolder. Nothing is printed to terminal beyond progress logs.

```bash
python projects/01_graph_neural_brain/brain_gnn.py
python projects/02_behavioral_disorder_prediction/behavioral_disorder_prediction.py
python projects/03_neural_signal_denoising/neural_signal_denoising.py
python projects/04_brain_age_prediction/brain_age_prediction.py
python projects/05_stdp_plasticity_simulator/stdp_simulator.py
```

Output files are written to:

```
results/
    01_brain_gnn/
        training_curves.png
        adhd_cv_results.png
        summary.txt
    02_disorder_prediction/
        shap_adhd.png
        shap_neurocognitive.png
        shap_alzheimer.png
        learning_curves.png
        summary.txt
    03_signal_denoising/
        snr_comparison.png
        classifier_accuracy.png
        parkinson_speech_report.png
        summary.txt
    04_brain_age/
        predicted_vs_actual.png
        model_comparison.png
        brain_age_gap.png
        feature_importance.png
        summary.txt
    05_stdp/
        stdp_window.png
        single_synapse.png
        network_competition.png
        pattern_selectivity.png
        summary.txt
```

---

## Tech Stack

| Category | Libraries |
|----------|-----------|
| Deep Learning | PyTorch, PyTorch Geometric |
| Classical ML | Scikit-learn, XGBoost |
| Explainability | SHAP |
| Signal Processing | SciPy |
| Neuroscience Data | neurodatasets |
| Visualisation | Matplotlib |

---
