import pickle
import time as systime
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.minimum_norm import apply_inverse, make_inverse_operator
from scipy.signal import argrelmax
from scipy.spatial import KDTree


DEFAULT_ROI_GROUPS = {
    "visual": ["lingual", "cuneus", "pericalcarine", "lateraloccipital", "inferiortemporal", "fusiform"],
    "auditory": ["superiortemporal", "transversetemporal", "middletemporal", "supramarginal", "bankssts"],
    "motor": ["precentral", "postcentral", "superiorparietal"],
}

DEFAULT_EXCLUDED_AREAS = ["inferiorparietal", "superiorfrontal", "temporalpole", "rostralmiddlefrontal"]
DEFAULT_TIME_WINDOWS = {
    "visual_window": (0.035, 0.045),
    "auditory_window": (0.053, 0.060),
    "motor_window": (0.070, 0.078),
}
DEFAULT_ICA_EXCLUDE = [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 17, 21, 22, 23, 28, 29, 30, 32, 33, 37, 38, 39, 40, 46, 48]


def _merge_labels(labels, area_names):
    selected = [label for label in labels if any(area in label.name for area in area_names)]
    if not selected:
        return None

    merged = selected[0]
    for label in selected[1:]:
        merged += label
    return merged


def _labels_to_mri_coords(label, trans):
    if label is None:
        return np.empty((0, 3))
    return mne.transforms.apply_trans(trans, label.pos)


def _build_roi_trees(labels_lh, labels_rh, trans, roi_groups, excluded_areas):
    roi_trees = {}
    for roi_name, area_names in roi_groups.items():
        merged_lh = _merge_labels(labels_lh, area_names)
        merged_rh = _merge_labels(labels_rh, area_names)
        coords = np.vstack([_labels_to_mri_coords(merged_lh, trans), _labels_to_mri_coords(merged_rh, trans)])
        coords = coords[np.isfinite(coords).all(axis=1)]
        if coords.size == 0:
            continue
        roi_trees[roi_name] = KDTree(coords)

    excluded_lh = _merge_labels(labels_lh, excluded_areas)
    excluded_rh = _merge_labels(labels_rh, excluded_areas)
    excluded_coords = np.vstack([_labels_to_mri_coords(excluded_lh, trans), _labels_to_mri_coords(excluded_rh, trans)])
    excluded_coords = excluded_coords[np.isfinite(excluded_coords).all(axis=1)]
    excluded_tree = KDTree(excluded_coords) if excluded_coords.size > 0 else None

    return roi_trees, excluded_tree


def _find_gfp_peaks(evoked, max_peaks: int):
    gfp = evoked.data.std(axis=0)
    order = max(len(evoked.times) // 30, 1)
    peaks = argrelmax(gfp, order=order, axis=0)[0]
    if len(peaks) > max_peaks:
        peaks = np.sort(peaks[np.argsort(gfp[peaks])[-max_peaks:]])
    if len(peaks) == 0:
        peaks = np.asarray([int(np.argmax(gfp))])
    return evoked.times[peaks]


def _compute_distances_to_rois(
    evoked,
    inverse_operator,
    trans,
    roi_trees,
    excluded_tree: Optional[KDTree],
    lambda2: float,
    method: str,
    top_k_vertices: int,
    exclusion_radius: float,
    show_stc: bool,
    subjects_dir,
):
    start_time = systime.time()
    stc = apply_inverse(evoked, inverse_operator, lambda2=lambda2, method=method, pick_ori=None)
    computation_time = systime.time() - start_time

    if show_stc:
        stc.plot(
            initial_time=stc.times[len(stc.times) // 2],
            hemi="both",
            subjects_dir=subjects_dir,
            smoothing_steps=7,
            size=(600, 600),
        )

    src = inverse_operator["src"]
    coords = []
    for src_space, vertices in zip(src[:2], stc.vertices[:2]):
        coords.append(src_space["rr"][vertices])
    coords = np.vstack(coords)

    all_distances = []
    for time_point in _find_gfp_peaks(evoked, max_peaks=top_k_vertices):
        time_idx = stc.time_as_index(time_point)[0]
        activity = stc.data[:, int(time_idx)]
        top_indices = np.argsort(activity)[::-1][:top_k_vertices]
        top_coords = coords[top_indices]
        mri_top_coords = mne.transforms.apply_trans(trans, top_coords)

        if excluded_tree is not None and len(mri_top_coords) > 0:
            excluded_distance, _ = excluded_tree.query(mri_top_coords)
            mri_top_coords = mri_top_coords[excluded_distance > exclusion_radius]

        if len(mri_top_coords) == 0:
            continue

        distances = {}
        for roi_name, tree in roi_trees.items():
            roi_distance, _ = tree.query(mri_top_coords)
            distances[roi_name] = float(np.mean(roi_distance) * 1000.0)
        all_distances.append(distances)

    if not all_distances:
        avg_distances = {roi_name: float("nan") for roi_name in roi_trees}
    else:
        avg_distances = {
            roi_name: float(np.mean([distance_map[roi_name] for distance_map in all_distances]))
            for roi_name in roi_trees
        }

    return {
        "computation_time_seconds": computation_time,
        "average_distance_mm": avg_distances,
    }


def run_subject_source_localization(
    subject_root: str,
    subject: str = "sample",
    subjects_dir: Optional[str] = None,
    roi_groups: Optional[Mapping[str, Sequence[str]]] = None,
    excluded_areas: Optional[Sequence[str]] = None,
    time_windows: Optional[Mapping[str, Tuple[float, float]]] = None,
    lambda2: float = 1.0 / 9.0,
    inverse_method: str = "MNE",
    top_k_vertices: int = 100,
    ica_n_components: int = 50,
    ica_random_state: int = 97,
    ica_exclude: Optional[Sequence[int]] = None,
    baseline: Tuple[float, float] = (0.0, 20.0),
    exclusion_radius: float = 0.005,
    show_plots: bool = False,
) -> Dict[str, object]:
    subject_root = Path(subject_root)
    subjects_dir = Path(subjects_dir) if subjects_dir is not None else mne.datasets.sample.data_path() / "subjects"
    roi_groups = dict(DEFAULT_ROI_GROUPS if roi_groups is None else roi_groups)
    excluded_areas = list(DEFAULT_EXCLUDED_AREAS if excluded_areas is None else excluded_areas)
    time_windows = dict(DEFAULT_TIME_WINDOWS if time_windows is None else time_windows)
    ica_exclude = list(DEFAULT_ICA_EXCLUDE if ica_exclude is None else ica_exclude)

    data = np.load(subject_root / "prepro_data.npy")
    if data.ndim != 2:
        raise ValueError(f"Expected prepro_data.npy with shape (channels, time), got {data.shape}.")

    with (subject_root / "info.pkl").open("rb") as f:
        info = pickle.load(f)

    event = np.array([[0, 0, 1]])
    epoch = mne.EpochsArray(data[np.newaxis, :, :], info, event)
    epoch.set_eeg_reference(ref_channels="average", projection=True)
    noise_cov = mne.compute_covariance(epoch, tmin=0, tmax=min(40, epoch.times[-1]), method=["shrunk", "empirical"])

    picks = mne.pick_types(epoch.info, eeg=True, eog=True)
    ica = mne.preprocessing.ICA(
        n_components=min(ica_n_components, max(len(picks), 1)),
        random_state=ica_random_state,
        max_iter="auto",
    )
    ica.fit(epoch, picks=picks, decim=3)
    epoch = ica.apply(epoch, exclude=[idx for idx in ica_exclude if idx < ica.n_components_])
    epoch.set_eeg_reference(ref_channels="average", projection=True)

    evoked = epoch.average()
    evoked.apply_baseline(baseline)

    trans = mne.read_trans(subject_root / "trans-trans.fif")
    src = mne.read_source_spaces(subject_root / "src-src.fif")
    bem = mne.read_bem_solution(subject_root / "bem_solution.fif")
    fwd = mne.read_forward_solution(subject_root / "fwd-fwd.fif")
    inverse_operator = make_inverse_operator(info, fwd, noise_cov, loose=0.2, depth=0.8)

    labels_lh = mne.read_labels_from_annot(subject, parc="aparc", hemi="lh", subjects_dir=subjects_dir)
    labels_rh = mne.read_labels_from_annot(subject, parc="aparc", hemi="rh", subjects_dir=subjects_dir)
    roi_trees, excluded_tree = _build_roi_trees(labels_lh, labels_rh, trans, roi_groups, excluded_areas)

    if show_plots:
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
        ax.plot(evoked.times, evoked.data.std(axis=0))
        ax.set_title("Global Field Power")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("GFP")
        plt.show()

    window_results = {}
    for window_name, (tmin, tmax) in time_windows.items():
        cropped = evoked.copy().crop(tmin=tmin, tmax=tmax)
        window_results[window_name] = _compute_distances_to_rois(
            evoked=cropped,
            inverse_operator=inverse_operator,
            trans=trans,
            roi_trees=roi_trees,
            excluded_tree=excluded_tree,
            lambda2=lambda2,
            method=inverse_method,
            top_k_vertices=top_k_vertices,
            exclusion_radius=exclusion_radius,
            show_stc=show_plots,
            subjects_dir=subjects_dir,
        )

    return {
        "subject_root": str(subject_root),
        "subject": subject,
        "time_windows": {name: list(bounds) for name, bounds in time_windows.items()},
        "roi_groups": {name: list(areas) for name, areas in roi_groups.items()},
        "window_results": window_results,
        "source_space_count": len(src),
        "source_vertex_count": int(sum(space["nuse"] for space in src)),
        "forward_shape": list(fwd["sol"]["data"].shape),
        "evoked_shape": list(evoked.data.shape),
    }
