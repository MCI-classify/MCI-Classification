import torch.nn as nn


def build_braindecode_model(
    model_name: str,
    n_chans: int,
    n_times: int,
    n_outputs: int,
    final_conv_length="auto",
) -> nn.Module:
    try:
        from braindecode.models import Deep4Net, EEGConformer, EEGNetv1, EEGNetv4, HybridNet
    except ImportError as exc:
        raise ImportError(
            "braindecode is required for the simple deep-learning baselines. "
            "Install it with `pip install braindecode mne skorch`."
        ) from exc

    model_name = model_name.lower()

    if model_name == "deep4":
        return Deep4Net(
            n_chans=n_chans,
            n_outputs=n_outputs,
            n_times=n_times,
            final_conv_length=final_conv_length,
        )

    if model_name == "eegnetv1":
        return EEGNetv1(
            n_chans=n_chans,
            n_outputs=n_outputs,
            n_times=n_times,
            final_conv_length=final_conv_length,
        )

    if model_name == "eegnetv4":
        return EEGNetv4(
            n_chans=n_chans,
            n_outputs=n_outputs,
            n_times=n_times,
            final_conv_length=final_conv_length,
        )

    if model_name == "hybrid":
        return HybridNet(
            n_chans=n_chans,
            n_outputs=n_outputs,
            n_times=n_times,
        )

    if model_name == "eegconformer":
        return EEGConformer(
            n_chans=n_chans,
            n_outputs=n_outputs,
            n_times=n_times,
            final_fc_length=final_conv_length,
            add_log_softmax=False,
        )

    raise ValueError(
        f"Unsupported model_name: {model_name}. "
        f"Choose from ['deep4', 'eegnetv1', 'eegnetv4', 'hybrid', 'eegconformer']."
    )
