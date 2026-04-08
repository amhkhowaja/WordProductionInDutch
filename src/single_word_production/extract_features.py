"""Feature extraction from intracranial EEG (iEEG) data in NWB format."""

import logging
from pathlib import Path

import numpy as np
import numpy.matlib as matlib
import pandas as pd
import scipy.fftpack
import scipy.io.wavfile
import scipy.signal
import scipy.stats
from pynwb import NWBHDF5IO

from single_word_production.mel_filter_bank import MelFilterBank
from single_word_production.config import (
    DEFAULT_BIDS_PATH,
    DEFAULT_FEATURES_PATH,
    WINDOW_LENGTH,
    FRAMESHIFT,
    MODEL_ORDER,
    STEP_SIZE,
    EEG_SAMPLE_RATE,
    AUDIO_SAMPLE_RATE_ORIGINAL,
    TARGET_AUDIO_SAMPLE_RATE,
    NUM_MEL_FILTERS,
)

logger = logging.getLogger(__name__)

_hilbert_fast = lambda x: scipy.signal.hilbert(
    x, scipy.fftpack.next_fast_len(len(x)), axis=0
)[: len(x)]


def extract_high_gamma(
    data: np.ndarray,
    sr: int,
    window_length: float = WINDOW_LENGTH,
    frameshift: float = FRAMESHIFT,
) -> np.ndarray:
    """Extract high-gamma band envelope features via Hilbert transform.

    Parameters
    ----------
    data : array (samples, channels)
        Raw EEG time series.
    sr : int
        Sampling rate.
    window_length : float
        Window length in seconds.
    frameshift : float
        Frame shift in seconds.

    Returns
    -------
    array (windows, channels)
        High-gamma feature matrix.
    """
    data = scipy.signal.detrend(data, axis=0)
    num_windows = int(np.floor((data.shape[0] - window_length * sr) / (frameshift * sr)))

    # Bandpass 70-170 Hz (high-gamma)
    sos = scipy.signal.iirfilter(4, [70 / (sr / 2), 170 / (sr / 2)], btype="bandpass", output="sos")
    data = scipy.signal.sosfiltfilt(sos, data, axis=0)
    # Notch filters for line noise harmonics
    for low, high in [(98, 102), (148, 152)]:
        sos = scipy.signal.iirfilter(4, [low / (sr / 2), high / (sr / 2)], btype="bandstop", output="sos")
        data = scipy.signal.sosfiltfilt(sos, data, axis=0)

    data = np.abs(_hilbert_fast(data))
    feat = np.zeros((num_windows, data.shape[1]))
    for win in range(num_windows):
        start = int(np.floor(win * frameshift * sr))
        stop = int(np.floor(start + window_length * sr))
        feat[win, :] = np.mean(data[start:stop, :], axis=0)
    return feat


def stack_features(
    features: np.ndarray,
    model_order: int = MODEL_ORDER,
    step_size: int = STEP_SIZE,
) -> np.ndarray:
    """Stack neighboring feature vectors to add temporal context.

    Parameters
    ----------
    features : array (windows, channels)
        Feature time series.
    model_order : int
        Number of context windows before and after.
    step_size : int
        Step between context windows.

    Returns
    -------
    array (windows, channels * (2*model_order+1))
        Stacked feature matrix.
    """
    margin = model_order * step_size
    n_out = features.shape[0] - 2 * margin
    n_feat = (2 * model_order + 1) * features.shape[1]
    stacked = np.zeros((n_out, n_feat))
    for idx, i in enumerate(range(margin, features.shape[0] - margin)):
        stacked[idx, :] = features[i - margin : i + margin + 1 : step_size, :].flatten()
    return stacked


def downsample_labels(
    labels: np.ndarray,
    sr: int,
    window_length: float = WINDOW_LENGTH,
    frameshift: float = FRAMESHIFT,
) -> np.ndarray:
    """Downsample string labels using the mode within each window.

    Parameters
    ----------
    labels : array of str
        Label time series.
    sr : int
        Sampling rate.
    window_length : float
        Window length in seconds.
    frameshift : float
        Frame shift in seconds.

    Returns
    -------
    array of str
        Downsampled labels.
    """
    num_windows = int(np.floor((labels.shape[0] - window_length * sr) / (frameshift * sr)))
    new_labels = np.empty(num_windows, dtype="S15")
    for w in range(num_windows):
        start = int(np.floor(w * frameshift * sr))
        stop = int(np.floor(start + window_length * sr))
        mode_result = scipy.stats.mode(labels[start:stop], keepdims=False)
        new_labels[w] = str(mode_result.mode).encode("ascii", errors="ignore").decode()
    return new_labels


def extract_mel_spectrogram(
    audio: np.ndarray,
    sr: int,
    window_length: float = WINDOW_LENGTH,
    frameshift: float = FRAMESHIFT,
    num_filters: int = NUM_MEL_FILTERS,
) -> np.ndarray:
    """Extract log mel-scaled spectrogram from audio.

    Parameters
    ----------
    audio : array
        Audio time series.
    sr : int
        Sampling rate.
    window_length : float
        Window length in seconds.
    frameshift : float
        Frame shift in seconds.
    num_filters : int
        Number of mel filter bands.

    Returns
    -------
    array (windows, num_filters)
        Log mel spectrogram.
    """
    num_windows = int(np.floor((audio.shape[0] - window_length * sr) / (frameshift * sr)))
    win_samples = int(np.floor(window_length * sr))
    win = scipy.signal.windows.hann(win_samples + 1, sym=False)[:win_samples]
    spec_bins = int(win_samples / 2 + 1)
    spectrogram = np.zeros((num_windows, spec_bins), dtype="complex")
    for w in range(num_windows):
        start = int(np.floor(w * frameshift * sr))
        stop = start + win_samples
        spectrogram[w, :] = np.fft.rfft(win * audio[start:stop])

    mfb = MelFilterBank(spectrogram.shape[1], num_filters, sr)
    return mfb.to_log_mels(np.abs(spectrogram)).astype("float")


def build_name_vector(
    electrodes: np.ndarray, model_order: int = MODEL_ORDER
) -> np.ndarray:
    """Create electrode name list including temporal context labels.

    Parameters
    ----------
    electrodes : array of str (n_elec, 1)
        Original electrode names.
    model_order : int
        Temporal context depth.

    Returns
    -------
    array of str
        Flattened name vector.
    """
    names = matlib.repmat(electrodes.astype(np.dtype(("U", 10))), 1, 2 * model_order + 1).T
    for i, off in enumerate(range(-model_order, model_order + 1)):
        names[i, :] = [e[0] + "T" + str(off) for e in electrodes]
    return names.flatten()


def run_extraction(
    bids_path: Path = DEFAULT_BIDS_PATH,
    output_path: Path = DEFAULT_FEATURES_PATH,
) -> None:
    """Run the full feature extraction pipeline for all participants.

    Parameters
    ----------
    bids_path : Path
        Path to the iBIDS dataset root.
    output_path : Path
        Path to save extracted features.
    """
    output_path.mkdir(parents=True, exist_ok=True)
    participants = pd.read_csv(bids_path / "participants.tsv", delimiter="\t")

    for participant in participants["participant_id"]:
        logger.info("Processing %s", participant)
        ieeg_dir = bids_path / participant / "ieeg"
        nwb_file = ieeg_dir / f"{participant}_task-wordProduction_ieeg.nwb"

        with NWBHDF5IO(str(nwb_file), "r") as io:
            nwbfile = io.read()
            eeg = nwbfile.acquisition["iEEG"].data[:]
            audio = nwbfile.acquisition["Audio"].data[:]
            words = np.array(nwbfile.acquisition["Stimulus"].data[:], dtype=str)

        channels = pd.read_csv(
            ieeg_dir / f"{participant}_task-wordProduction_channels.tsv", delimiter="\t"
        )
        channels = np.array(channels["name"])

        # Extract and stack high-gamma features
        feat = extract_high_gamma(eeg, EEG_SAMPLE_RATE)
        feat = stack_features(feat)

        # Downsample and save audio
        audio = scipy.signal.decimate(audio, int(AUDIO_SAMPLE_RATE_ORIGINAL / TARGET_AUDIO_SAMPLE_RATE))
        scaled = np.array(audio / np.max(np.abs(audio)) * 32767, dtype=np.int16)
        scipy.io.wavfile.write(str(output_path / f"{participant}_orig_audio.wav"), TARGET_AUDIO_SAMPLE_RATE, scaled)

        # Extract mel spectrogram
        mel_spec = extract_mel_spectrogram(scaled, TARGET_AUDIO_SAMPLE_RATE)

        # Align labels
        margin = MODEL_ORDER * STEP_SIZE
        words = downsample_labels(words, EEG_SAMPLE_RATE)
        words = words[margin : words.shape[0] - margin]
        mel_spec = mel_spec[margin : mel_spec.shape[0] - margin, :]

        # Trim to matching length
        min_len = min(mel_spec.shape[0], feat.shape[0])
        mel_spec, feat = mel_spec[:min_len, :], feat[:min_len, :]

        feature_names = build_name_vector(channels[:, None])

        # Save
        np.save(output_path / f"{participant}_feat.npy", feat)
        np.save(output_path / f"{participant}_procWords.npy", words)
        np.save(output_path / f"{participant}_spec.npy", mel_spec)
        np.save(output_path / f"{participant}_feat_names.npy", feature_names)
        logger.info("Saved features for %s", participant)


def main():
    """CLI entry point for feature extraction."""
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Extract features from iEEG NWB data")
    parser.add_argument("--bids-path", type=Path, default=DEFAULT_BIDS_PATH, help="Path to iBIDS dataset")
    parser.add_argument("--output-path", type=Path, default=DEFAULT_FEATURES_PATH, help="Output directory")
    args = parser.parse_args()
    run_extraction(bids_path=args.bids_path, output_path=args.output_path)


if __name__ == "__main__":
    main()
