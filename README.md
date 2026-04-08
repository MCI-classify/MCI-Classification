# MCI Classification

This repository provides code for EEG-based mild cognitive impairment (MCI) classification. This codebase corresponds to the paper: *Evaluating the Biological Meaning of Neural Network Decisions in EEG-Based MCI Detection*

<p align="center">
  <img src="assets/framework.png" alt="Overview of the Multi-Level Neuro-Consistency Analysis Framework" width="900">
</p>

*Figure 1: Overview of the Multi-Level Neuro-Consistency Analysis Framework. (A) End-to-end analysis pipeline: EEG recordings from two clinical centers were preprocessed and used to train a lightweight Transformer to estimate continuous cognitive-risk scores. (B) Cross-cohort validation of model robustness across AD populations and multi-center datasets. (C) Clustering in the embedding space to identify data-driven cognitive-risk subgroups. (D) Behavioral alignment between model-derived cognitive-risk scores and MoCA performance, demonstrating a graded decline across risk levels. (E) Knowledge distillation mapping model outputs onto interpretable EEG features to reveal electrophysiological markers underlying predictions. (F) Perturbation-based spatial analysis identifying cortical regions whose removal most strongly alters cognitive-risk estimates.*

## Repository Layout

```text
mci_classification_open_source/
|- assets/
|  `- framework.png
|- core/
|  |- braindecode_models.py
|  |- data.py
|  |- neural_experiment.py
|  |- svm_utils.py
|  |- training.py
|  |- transformer_model.py
|  `- utils.py
|- data/
|  `- README.md
|- scripts/
|  |- evaluate_checkpoints.py
|  |- inspect_source_arrays.py
|  |- plot_cv_roc.py
|  |- run_source_localization.py
|  |- run_voxel_masking.py
|  |- train_simple_models.py
|  |- train_svm.py
|  `- train_transformer.py
|- source_analysis/
|  |- data_utils.py
|  |- mne_examples.py
|  |- subject_localization.py
|  |- voxel_masking.py
|  `- README.md
|- .gitignore
`- requirements.txt
```

## Expected Data Format

Place the dataset inside `data/` using the following file names:
- `data/signals.npy`: EEG array with shape `(N, 62, 30000)`
- `data/labels.npy`: binary labels with shape `(N,)`

The code performs subject-wise z-score normalization internally.
The default 5-fold protocol is:
- train on 4 folds
- split the held-out fold into validation and test halves
- use random 10,000-point crops from 30,000-point EEG sequences

## Installation

```bash
cd mci_classification_open_source
python -m pip install -r requirements.txt
```

## Training

Transformer:

```bash
python scripts/train_transformer.py --device cuda:0
```

Braindecode baselines:

```bash
python scripts/train_simple_models.py --model_name eegnetv4 --device cuda:0
python scripts/train_simple_models.py --model_name deep4 --device cuda:0
python scripts/train_simple_models.py --model_name eegnetv1 --device cuda:0
python scripts/train_simple_models.py --model_name eegconformer --device cuda:0
```

SVM baseline:

```bash
python scripts/train_svm.py
```

## Evaluation

Evaluate saved checkpoints and export ROC arrays:

```bash
python scripts/evaluate_checkpoints.py \
  --family transformer \
  --checkpoint_dir outputs/transformer/<run_name>/checkpoints \
  --output_dir outputs/transformer/<run_name>/roc_eval \
  --device cuda:0
```

For Braindecode models:

```bash
python scripts/evaluate_checkpoints.py \
  --family simple \
  --model_name eegnetv4 \
  --checkpoint_dir outputs/simple_models/eegnetv4/<run_name>/checkpoints \
  --output_dir outputs/simple_models/eegnetv4/<run_name>/roc_eval \
  --device cuda:0
```

Plot the 5-fold ROC curves:

```bash
python scripts/plot_cv_roc.py \
  --roc_dir outputs/transformer/<run_name>/roc \
  --output_path outputs/transformer/<run_name>/plots/roc.png
```

## Source Analysis

The source-analysis utilities operate on source-space EEG derivatives rather than the raw
classification dataset. In practice, this part of the pipeline expects three kinds of inputs:

- subject-level source-analysis arrays, such as EEG segments, labels, cognitive scores, or
  learned embeddings that have already been aligned at the sample level
- subject reconstruction files required by MNE, for example MRI-derived geometry, transforms,
  BEM models, and forward solutions
- matrix-form source representations used for masking or attribution analysis, such as leadfield
  matrices and source-activity tensors

The exact file organization can vary by dataset, but the arrays passed to the scripts must be
consistent in sample order and dimensions.

Inspect source-analysis arrays:

```bash
python scripts/inspect_source_arrays.py \
  --signal_path /path/to/source_level_eeg.npy \
  --moca_path /path/to/cognitive_scores.npy \
  --embedding_path /path/to/sample_embeddings.npy \
  --label_path /path/to/source_labels.npy
```

Run subject-level source localization:

```bash
python scripts/run_source_localization.py \
  --subject_root /path/to/subject_directory \
  --subject subject_id \
  --subjects_dir /path/to/freesurfer/subjects \
  --output_json outputs/source_analysis/sample_subject_summary.json
```

Run voxel masking analysis:

```bash
python scripts/run_voxel_masking.py \
  --checkpoint_path outputs/transformer/<run_name>/checkpoints/fold_0_best.pt \
  --leadfield_dir /path/to/leadfield_matrices \
  --stc_dir /path/to/source_activity_matrices \
  --output_path outputs/source_analysis/source_analysis_matrix.npy \
  --device cuda:0
```

## Output Structure

Training runs are written to `outputs/`:
- `checkpoints/`: best checkpoints and periodic snapshots
- `records/`: per-fold metrics and `summary.json`
- `plots/`: loss/accuracy curves
- `roc/`: fold-level `labels`, `preds`, and `probs` arrays for ROC analysis
