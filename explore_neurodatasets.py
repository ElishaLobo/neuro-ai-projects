"""
Exploration script for neurodatasets package.
Run this locally to see exactly which datasets and columns are available
before integrating them into the projects.

Usage:
    python explore_neurodatasets.py
"""

import neurodatasets as nd
import pandas as pd

# Candidate datasets per project
CANDIDATES = {
    "Project 01 - Brain Connectivity (GNN)": [
        "oasis_longitudinal_mri",
        "gray_matter_patterns",
        "white_matter_patterns",
        "hippocampus_lesions",
        "medial_temporal_lobe",
        "brain_expression",
        "human_brain_markers",
    ],
    "Project 02 - Disorder Risk Prediction": [
        "adhd_symptoms",
        "frontal_lobe_adhd",
        "alzheimers_biomarkers",
        "alzheimer_smoking",
        "amyloid_cognitive_impairment",
        "schizophrenia_diagnosis",
        "dopamine_schizophrenic",
        "neurocognitive_psychiatric",
        "adolescent_mental_health",
        "sleep_performance",
        "wechsler_wais_scores",
    ],
    "Project 03 - Neural Signal Denoising": [
        "parkinson_voice_features",
        "parkinson_speech",
        "epilepsy_seizures",
        "epileptic_qol",
        "sleep_stages_cts",
        "violin_brain_activity",
        "stuttering_metronome",
    ],
}

SEP = "=" * 70

for project, datasets in CANDIDATES.items():
    print(f"\n{SEP}")
    print(f"  {project}")
    print(SEP)
    for name in datasets:
        try:
            df = nd.load_dataset(name)
            print(f"\n  [{name}]")
            print(f"    Shape   : {df.shape}")
            print(f"    Columns : {list(df.columns)}")
            print(f"    Dtypes  :\n{df.dtypes.to_string()}")
            print(f"    Sample  :\n{df.head(2).to_string()}")
            # Check for NaNs
            nan_cols = df.columns[df.isnull().any()].tolist()
            if nan_cols:
                print(f"    NaN cols: {nan_cols}")
        except Exception as e:
            print(f"\n  [{name}]  ERROR: {e}")

print(f"\n{SEP}")
print("  Done. Paste the output back to Claude to generate the integrations.")
print(SEP)
