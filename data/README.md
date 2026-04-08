# Data Placement

Do not commit real data into this repository.

Expected files:
- `signals.npy`: EEG data with shape `(N, 62, 30000)`
- `labels.npy`: binary labels with shape `(N,)`

The training scripts read these paths by default:
- `data/signals.npy`
- `data/labels.npy`

If your local file names are different, pass them explicitly with `--data_path` and `--label_path`.
