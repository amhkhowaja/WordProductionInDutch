"""Griffin-Lim waveform reconstruction from spectrograms."""

import numpy as np
from scipy.signal.windows import hann


def stft(x: np.ndarray, fftsize: int = 1024, overlap: int = 4) -> np.ndarray:
    """Compute the Short-Time Fourier Transform.

    Parameters
    ----------
    x : array
        Input signal.
    fftsize : int
        FFT window size.
    overlap : int
        Overlap factor (hop = fftsize / overlap).

    Returns
    -------
    array
        Complex STFT matrix.
    """
    hop = int(fftsize / overlap)
    w = hann(fftsize + 1, sym=False)[:fftsize]
    return np.array([
        np.fft.rfft(w * x[i : i + fftsize])
        for i in range(0, len(x) - fftsize, hop)
    ])


def istft(X: np.ndarray, overlap: int = 4) -> np.ndarray:
    """Compute the Inverse Short-Time Fourier Transform.

    Parameters
    ----------
    X : array
        Complex STFT matrix.
    overlap : int
        Overlap factor.

    Returns
    -------
    array
        Reconstructed time-domain signal.
    """
    fftsize = (X.shape[1] - 1) * 2
    hop = int(fftsize / overlap)
    w = hann(fftsize + 1, sym=False)[:fftsize]
    x = np.zeros(X.shape[0] * hop)
    for n, i in enumerate(range(0, len(x) - fftsize, hop)):
        x[i : i + fftsize] += np.real(np.fft.irfft(X[n])) * w
    return x


def reconstruct_wav(
    spec: np.ndarray,
    length: int,
    fftsize: int = 1024,
    overlap: int = 4,
    num_iterations: int = 8,
) -> np.ndarray:
    """Reconstruct a waveform from a magnitude spectrogram using Griffin-Lim.

    Parameters
    ----------
    spec : array (frames, freq_bins)
        Magnitude spectrogram.
    length : int
        Desired output signal length hint.
    fftsize : int
        FFT window size.
    overlap : int
        Overlap factor.
    num_iterations : int
        Number of Griffin-Lim iterations.

    Returns
    -------
    array
        Reconstructed waveform.
    """
    reconstructed = np.random.rand(length * 2)
    for _ in range(num_iterations):
        x = stft(reconstructed, fftsize=fftsize, overlap=overlap)
        z = spec * np.exp(1j * np.angle(x[: spec.shape[0], :]))
        re = istft(z, overlap=overlap)
        reconstructed[: len(re)] = re
    return reconstructed[: len(re)]
