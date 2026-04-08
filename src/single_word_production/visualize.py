"""Visualization of reconstruction results."""

import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import scipy.io.wavfile as wavfile

from single_word_production.config import (
    DEFAULT_FEATURES_PATH,
    DEFAULT_RESULTS_PATH,
    FRAMESHIFT,
    EEG_SAMPLE_RATE,
)

logger = logging.getLogger(__name__)


def _despine(ax):
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)


def _style_axis(ax, fontsize=20, linewidth=2):
    plt.setp(ax.spines.values(), linewidth=linewidth)
    ax.xaxis.set_tick_params(width=linewidth)
    ax.yaxis.set_tick_params(width=linewidth)
    ax.xaxis.label.set_fontsize(fontsize)
    ax.yaxis.label.set_fontsize(fontsize)
    for label in ax.get_yticklabels() + ax.get_xticklabels():
        label.set_fontsize(fontsize)
    _despine(ax)


def plot_correlation_results(
    result_path: Path = DEFAULT_RESULTS_PATH,
    save: bool = True,
) -> None:
    """Plot bar chart and spectral-bin correlation curves.

    Parameters
    ----------
    result_path : Path
        Directory containing result .npy files.
    save : bool
        Whether to save figures to disk.
    """
    all_res = np.load(result_path / "linearResults.npy")
    colors = [f"C{i}" for i in range(all_res.shape[0])]

    mean_corrs = np.mean(all_res, axis=(1, 2))
    std_corrs = np.std(all_res, axis=(1, 2))

    fig, ax = plt.subplots(1, 2, figsize=(14, 7))

    # Bar plot
    x = range(len(mean_corrs))
    ax[0].bar(x, mean_corrs, yerr=std_corrs, alpha=0.5, color=colors)
    for p in range(all_res.shape[0]):
        ax[0].scatter(
            np.zeros(all_res.shape[1]) + p,
            np.mean(all_res[p], axis=1),
            color=colors[p],
        )
    ax[0].set_xticks(list(x))
    ax[0].set_xticklabels([f"sub-{i+1:02d}" for i in x], rotation=45, ha="right", fontsize=20)
    ax[0].set_ylim(0, 1)
    ax[0].set_ylabel("Correlation")
    ax[0].set_title("a", fontsize=20, fontweight="bold")
    _style_axis(ax[0])

    # Spectral bin curves
    spec_mean = np.mean(all_res, axis=1)
    spec_std = np.std(all_res, axis=1)
    spec_bins = np.arange(all_res.shape[2])
    for p in range(all_res.shape[0]):
        ax[1].plot(spec_bins, spec_mean[p], color=colors[p])
        error = spec_std[p] / np.sqrt(all_res.shape[1])
        ax[1].fill_between(spec_bins, spec_mean[p] - error, spec_mean[p] + error, alpha=0.5, color=colors[p])
    ax[1].set_ylim(0, 1)
    ax[1].set_xlim(0, len(spec_bins))
    ax[1].set_xlabel("Spectral Bin")
    ax[1].set_ylabel("Correlation")
    ax[1].set_title("b", fontsize=20, fontweight="bold")
    _style_axis(ax[1])

    plt.tight_layout()
    if save:
        plt.savefig(result_path / "results.png", dpi=600)
    plt.show()


def plot_spectrogram_example(
    participant: str = "sub-06",
    start_s: float = 5.5,
    stop_s: float = 19.5,
    feat_path: Path = DEFAULT_FEATURES_PATH,
    result_path: Path = DEFAULT_RESULTS_PATH,
    save: bool = True,
) -> None:
    """Plot original vs reconstructed spectrogram for a participant.

    Parameters
    ----------
    participant : str
        Participant ID.
    start_s : float
        Start time in seconds.
    stop_s : float
        Stop time in seconds.
    feat_path : Path
        Features directory.
    result_path : Path
        Results directory.
    save : bool
        Whether to save figures.
    """
    rec_spec = np.load(result_path / f"{participant}_predicted_spec.npy")
    spectrogram = np.load(feat_path / f"{participant}_spec.npy")
    words = np.load(feat_path / f"{participant}_procWords.npy")[
        int(start_s * EEG_SAMPLE_RATE) : int(stop_s * EEG_SAMPLE_RATE)
    ]
    words = [words[w] for w in np.arange(1, len(words)) if words[w] != words[w - 1] and words[w] != ""]

    fps = int(1 / FRAMESHIFT)
    p_sta, p_sto = int(start_s * fps), int(stop_s * fps)

    fig, ax = plt.subplots(2, sharex=True)
    ax[0].imshow(np.flipud(spectrogram[p_sta:p_sto].T), cmap="viridis", aspect="auto")
    ax[0].set_ylabel("Log Mel-Spec Bin")
    ax[1].imshow(np.flipud(rec_spec[p_sta:p_sto].T), cmap="viridis", aspect="auto")
    ax[1].set_ylabel("Log Mel-Spec Bin")
    ax[1].set_xticks(np.arange(fps, spectrogram[p_sta:p_sto].shape[0], 3 * fps))
    ax[1].set_xticklabels(words)

    if save:
        plt.savefig(result_path / "spec_example.png", dpi=600)
        matplotlib.rcParams["pdf.fonttype"] = 42
        matplotlib.rcParams["ps.fonttype"] = 42
        plt.savefig(result_path / "spec_example.pdf", transparent=True)
    plt.show()


def plot_waveform_example(
    participant: str = "sub-06",
    start_s: float = 5.5,
    stop_s: float = 19.5,
    feat_path: Path = DEFAULT_FEATURES_PATH,
    result_path: Path = DEFAULT_RESULTS_PATH,
    save: bool = True,
) -> None:
    """Plot original vs reconstructed waveforms.

    Parameters
    ----------
    participant : str
        Participant ID.
    start_s : float
        Start time in seconds.
    stop_s : float
        Stop time in seconds.
    feat_path : Path
        Features directory.
    result_path : Path
        Results directory.
    save : bool
        Whether to save figures.
    """
    rate, audio = wavfile.read(result_path / f"{participant}_orig_synthesized.wav")
    _, rec_audio = wavfile.read(result_path / f"{participant}_predicted.wav")

    orig = audio[int(start_s * rate) : int(stop_s * rate)]
    rec = rec_audio[int(start_s * rate) : int(stop_s * rate)]

    words = np.load(feat_path / f"{participant}_procWords.npy")[
        int(start_s * EEG_SAMPLE_RATE) : int(stop_s * EEG_SAMPLE_RATE)
    ]
    words = [words[w] for w in np.arange(1, len(words)) if words[w] != words[w - 1] and words[w] != ""]

    fig, axarr = plt.subplots(2, sharex=True)
    axarr[0].plot(orig)
    axarr[1].plot(rec)

    xts = np.arange(rate, orig.shape[0] + 1, 3 * rate)
    axarr[1].set_xticks(xts)
    axarr[1].set_xticklabels(words)
    axarr[0].set_xlim([0, orig.shape[0]])
    axarr[0].set_ylim([-np.max(np.abs(orig)), np.max(np.abs(orig))])
    axarr[1].set_ylim([-np.max(np.abs(rec)), np.max(np.abs(rec))])

    axarr[0].set_ylabel("Amplitude")
    axarr[1].set_ylabel("Amplitude")
    axarr[0].text(orig.shape[0], 0, "Original", ha="left", va="center", rotation="vertical")
    axarr[1].text(orig.shape[0], 0, "Reconstruction", ha="left", va="center", rotation="vertical")

    for a in axarr:
        a.set_yticks([])
        _despine(a)
        a.spines["bottom"].set_visible(False)

    if save:
        plt.savefig(result_path / "wav_example.png", dpi=600)
        matplotlib.rcParams["pdf.fonttype"] = 42
        matplotlib.rcParams["ps.fonttype"] = 42
        plt.savefig(result_path / "wav_example.pdf", transparent=True)
    plt.show()


def main():
    """CLI entry point for visualization."""
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Visualize reconstruction results")
    parser.add_argument("--feat-path", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--result-path", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--participant", default="sub-06")
    args = parser.parse_args()

    plot_correlation_results(result_path=args.result_path)
    plot_spectrogram_example(participant=args.participant, feat_path=args.feat_path, result_path=args.result_path)
    plot_waveform_example(participant=args.participant, feat_path=args.feat_path, result_path=args.result_path)


if __name__ == "__main__":
    main()
