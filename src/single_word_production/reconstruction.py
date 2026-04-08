"""Spectrogram reconstruction from neural features using PCA + Linear Regression."""

import logging
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wavfile
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from single_word_production.mel_filter_bank import MelFilterBank
from single_word_production.reconstruct_wave import reconstruct_wav
from single_word_production.config import (
    DEFAULT_FEATURES_PATH,
    DEFAULT_RESULTS_PATH,
    PARTICIPANT_IDS,
    WINDOW_LENGTH,
    FRAMESHIFT,
    TARGET_AUDIO_SAMPLE_RATE,
    NUM_FOLDS,
    NUM_PCA_COMPONENTS,
    NUM_MEL_FILTERS,
    NUM_RANDOM_PERMUTATIONS,
)

logger = logging.getLogger(__name__)


def create_audio(
    spectrogram: np.ndarray,
    audio_sr: int = TARGET_AUDIO_SAMPLE_RATE,
    win_length: float = WINDOW_LENGTH,
    frameshift: float = FRAMESHIFT,
) -> np.ndarray:
    """Synthesize audio waveform from a spectrogram via Griffin-Lim.

    Parameters
    ----------
    spectrogram : array (frames, mel_bins)
        Log mel spectrogram.
    audio_sr : int
        Target audio sampling rate.
    win_length : float
        Window length in seconds.
    frameshift : float
        Frame shift in seconds.

    Returns
    -------
    array of int16
        Scaled audio waveform.
    """
    fft_size = int(audio_sr * win_length)
    mfb = MelFilterBank(fft_size // 2 + 1, spectrogram.shape[1], audio_sr)
    overlap = int(win_length / frameshift)
    hop = max(1, spectrogram.shape[0] // 10)
    linear_spec = mfb.from_log_mels(spectrogram)

    rec_audio = np.array([])
    for w in range(0, spectrogram.shape[0], hop):
        chunk = linear_spec[w : min(w + hop, linear_spec.shape[0]), :]
        rec = reconstruct_wav(chunk, chunk.shape[0] * chunk.shape[1], fftsize=fft_size, overlap=overlap)
        rec_audio = np.append(rec_audio, rec)

    return np.array(rec_audio / np.max(np.abs(rec_audio)) * 32767, dtype=np.int16)


def run_reconstruction(
    feat_path: Path = DEFAULT_FEATURES_PATH,
    result_path: Path = DEFAULT_RESULTS_PATH,
    participants: list[str] | None = None,
) -> dict:
    """Run 10-fold cross-validated spectrogram reconstruction.

    Parameters
    ----------
    feat_path : Path
        Directory containing extracted features.
    result_path : Path
        Directory to save results.
    participants : list of str, optional
        Participant IDs to process. Defaults to all 10.

    Returns
    -------
    dict
        Keys: 'correlations', 'random_control', 'explained_variance'.
    """
    result_path.mkdir(parents=True, exist_ok=True)
    pts = participants or PARTICIPANT_IDS

    kf = KFold(NUM_FOLDS, shuffle=False)
    all_res = np.zeros((len(pts), NUM_FOLDS, NUM_MEL_FILTERS))
    explained_var = np.zeros((len(pts), NUM_FOLDS))
    random_ctrl = np.zeros((len(pts), NUM_RANDOM_PERMUTATIONS, NUM_MEL_FILTERS))

    for p_idx, pt in enumerate(pts):
        logger.info("Reconstructing %s", pt)
        spectrogram = np.load(feat_path / f"{pt}_spec.npy")
        data = np.load(feat_path / f"{pt}_feat.npy")

        rec_spec = np.zeros(spectrogram.shape)
        rs = np.zeros((NUM_FOLDS, spectrogram.shape[1]))

        for k, (train, test) in enumerate(kf.split(data)):
            mu, std = np.mean(data[train], axis=0), np.std(data[train], axis=0)
            train_z = (data[train] - mu) / std
            test_z = (data[test] - mu) / std

            pca = PCA()
            pca.fit(train_z)
            explained_var[p_idx, k] = np.sum(pca.explained_variance_ratio_[:NUM_PCA_COMPONENTS])
            train_pca = train_z @ pca.components_[:NUM_PCA_COMPONENTS].T
            test_pca = test_z @ pca.components_[:NUM_PCA_COMPONENTS].T

            est = LinearRegression(n_jobs=-1)
            est.fit(train_pca, spectrogram[train])
            rec_spec[test] = est.predict(test_pca)

            for b in range(spectrogram.shape[1]):
                rs[k, b], _ = pearsonr(spectrogram[test, b], rec_spec[test, b])

        logger.info("%s mean correlation: %.4f", pt, np.mean(rs))
        all_res[p_idx] = rs

        # Random baseline
        for r in range(NUM_RANDOM_PERMUTATIONS):
            split = np.random.randint(int(spectrogram.shape[0] * 0.1), int(spectrogram.shape[0] * 0.9))
            shuffled = np.concatenate((spectrogram[split:], spectrogram[:split]))
            for b in range(spectrogram.shape[1]):
                random_ctrl[p_idx, r, b], _ = pearsonr(spectrogram[:, b], shuffled[:, b])

        np.save(result_path / f"{pt}_predicted_spec.npy", rec_spec)

        rec_wav = create_audio(rec_spec)
        wavfile.write(str(result_path / f"{pt}_predicted.wav"), TARGET_AUDIO_SAMPLE_RATE, rec_wav)

        orig_wav = create_audio(spectrogram)
        wavfile.write(str(result_path / f"{pt}_orig_synthesized.wav"), TARGET_AUDIO_SAMPLE_RATE, orig_wav)

    np.save(result_path / "linearResults.npy", all_res)
    np.save(result_path / "randomResults.npy", random_ctrl)
    np.save(result_path / "explainedVariance.npy", explained_var)

    return {"correlations": all_res, "random_control": random_ctrl, "explained_variance": explained_var}


def main():
    """CLI entry point for reconstruction."""
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Reconstruct spectrograms from neural features")
    parser.add_argument("--feat-path", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--result-path", type=Path, default=DEFAULT_RESULTS_PATH)
    args = parser.parse_args()
    run_reconstruction(feat_path=args.feat_path, result_path=args.result_path)


if __name__ == "__main__":
    main()
