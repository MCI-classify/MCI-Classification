# Source Analysis

This module contains source-space analysis utilities associated with the EEG-based MCI classification pipeline.

Included functionality:
- input inspection for source-analysis arrays
- MNE sample-data examples for source space, mixed source space, and parcellation time courses
- subject-level source localization with ROI distance summaries
- voxel masking analysis coupled with the Transformer classifier

The source-localization workflow expects subject-specific MNE artifacts such as:
- `prepro_data.npy`
- `info.pkl`
- `trans-trans.fif`
- `src-src.fif`
- `bem_solution.fif`
- `fwd-fwd.fif`

The voxel masking workflow expects:
- lead-field matrices, e.g. `leadfield_matrix_0.npy`
- source time-course matrices, e.g. `stc_data_0.npy`
