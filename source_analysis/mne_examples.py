from pathlib import Path
from typing import Dict, Iterable, Optional

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.minimum_norm import apply_inverse, make_inverse_operator


def build_sample_surface_source_space(
    output_path: Optional[str] = None,
    spacing: str = "oct6",
    show_plot: bool = False,
):
    data_path = mne.datasets.sample.data_path()
    subjects_dir = data_path / "subjects"
    subject = "sample"

    src = mne.setup_source_space(subject, spacing=spacing, subjects_dir=subjects_dir, add_dist=False)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        src.save(output_path, overwrite=True)

    if show_plot:
        mne.viz.plot_bem(subject=subject, subjects_dir=subjects_dir, src=src, orientation="coronal")

    return src


def run_sample_mixed_source_space_inverse(
    volume_labels: Optional[Iterable[str]] = None,
    export_volume_path: Optional[str] = None,
    show_plots: bool = False,
) -> Dict[str, object]:
    data_path = mne.datasets.sample.data_path()
    subject = "sample"
    data_dir = data_path / "MEG" / subject
    subjects_dir = data_path / "subjects"
    bem_dir = subjects_dir / subject / "bem"

    if volume_labels is None:
        volume_labels = [
            "Left-Amygdala",
            "Left-Thalamus-Proper",
            "Left-Cerebellum-Cortex",
            "Brain-Stem",
            "Right-Amygdala",
            "Right-Thalamus-Proper",
            "Right-Cerebellum-Cortex",
        ]

    src = mne.setup_source_space(subject, spacing="oct5", add_dist=False, subjects_dir=subjects_dir)
    vol_src = mne.setup_volume_source_space(
        subject,
        mri=subjects_dir / subject / "mri" / "aseg.mgz",
        pos=10.0,
        bem=bem_dir / f"{subject}-5120-bem.fif",
        volume_label=list(volume_labels),
        subjects_dir=subjects_dir,
        add_interpolator=False,
        verbose=True,
    )
    src += vol_src

    if export_volume_path is not None:
        export_volume_path = Path(export_volume_path)
        export_volume_path.parent.mkdir(parents=True, exist_ok=True)
        src.export_volume(export_volume_path, mri_resolution=True, overwrite=True)

    fwd = mne.make_forward_solution(
        data_dir / f"{subject}_audvis-ave.fif",
        data_dir / f"{subject}_audvis_raw-trans.fif",
        src,
        bem_dir / f"{subject}-5120-bem-sol.fif",
        mindist=5.0,
        meg=True,
        eeg=False,
        n_jobs=None,
    )
    evoked = mne.read_evokeds(data_dir / f"{subject}_audvis-ave.fif", condition="Left Auditory", baseline=(None, 0))
    noise_cov = mne.read_cov(data_dir / f"{subject}_audvis-shrunk-cov.fif")
    inverse_operator = make_inverse_operator(
        evoked.info,
        fwd,
        noise_cov,
        depth=None,
        loose=dict(surface=0.2, volume=1.0),
        verbose=True,
    )
    stc = apply_inverse(evoked, inverse_operator, 1.0 / 9.0, "dSPM", pick_ori=None)

    if show_plots:
        stc.surface().plot(initial_time=0.1, subjects_dir=subjects_dir, smoothing_steps=7)
        stc.volume().plot(initial_time=0.1, src=inverse_operator["src"], subjects_dir=subjects_dir)

    return {
        "source_space_count": len(src),
        "vertex_count": int(sum(space["nuse"] for space in src)),
        "leadfield_shape": list(fwd["sol"]["data"].shape),
        "stc_shape": list(stc.data.shape),
    }


def extract_sample_parcellation_timecourses(
    parc: str = "aparc",
    condition: str = "Left Auditory",
    show_plot: bool = False,
) -> Dict[str, object]:
    data_path = mne.datasets.sample.data_path()
    raw_fname = data_path / "MEG" / "sample" / "sample_audvis_raw.fif"
    trans_fname = data_path / "MEG" / "sample" / "sample_audvis_raw-trans.fif"
    subjects_dir = data_path / "subjects"
    subject = "sample"

    src = mne.setup_source_space(subject, spacing="oct6", subjects_dir=subjects_dir, add_dist=False)
    model = mne.make_bem_model(subject=subject, ico=4, conductivity=(0.3,), subjects_dir=subjects_dir)
    bem = mne.make_bem_solution(model)
    fwd = mne.make_forward_solution(
        raw_fname,
        trans=trans_fname,
        src=src,
        bem=bem,
        meg=True,
        eeg=False,
        mindist=5.0,
        n_jobs=None,
        verbose=True,
    )

    labels = mne.read_labels_from_annot(subject, parc=parc, subjects_dir=subjects_dir)
    evoked = mne.read_evokeds(
        data_path / "MEG" / "sample" / "sample_audvis-ave.fif",
        condition=condition,
        baseline=(None, 0),
    )
    noise_cov = mne.read_cov(data_path / "MEG" / "sample" / "sample_audvis-shrunk-cov.fif")
    inverse_operator = make_inverse_operator(evoked.info, fwd, noise_cov, loose=0.2, depth=0.8)
    stc = apply_inverse(evoked, inverse_operator, lambda2=1.0 / 9.0, method="dSPM")
    label_ts = mne.extract_label_time_course(stc, labels, src, mode="mean")

    if show_plot and label_ts.shape[0] >= 2:
        fig, ax = plt.subplots(1, figsize=(6, 4), layout="constrained")
        ax.plot(1e3 * stc.times, label_ts[0], label=labels[0].name)
        ax.plot(1e3 * stc.times, label_ts[1], label=labels[1].name)
        ax.set(xlabel="Time (ms)", ylabel="Activation")
        ax.legend()
        plt.show()

    return {
        "parc": parc,
        "condition": condition,
        "label_count": len(labels),
        "label_timecourse_shape": list(label_ts.shape),
    }
