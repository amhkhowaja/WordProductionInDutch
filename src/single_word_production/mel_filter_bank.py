"""Mel-scaled filter bank for spectrogram compression."""

import math
import numpy as np


class MelFilterBank:
    """Applies mel-scaled triangular filter banks to spectrograms.

    Parameters
    ----------
    spec_size : int
        Number of frequency bins in the input spectrogram.
    num_coefficients : int
        Number of mel filter bands.
    sample_rate : int
        Audio sampling rate in Hz.
    """

    def __init__(self, spec_size: int, num_coefficients: int, sample_rate: int):
        num_bands = int(num_coefficients)
        max_mel = self._freq_to_mel(sample_rate / 2.0)
        mel_step = max_mel / (num_bands + 1)
        mel_edges = np.arange(0, num_bands + 2) * mel_step

        center_indices = [
            self._freq_to_bin(math.floor(self._mel_to_freq(m)), sample_rate, spec_size)
            for m in mel_edges
        ]

        filter_matrix = np.zeros((num_bands, spec_size))
        for i in range(num_bands):
            start, center, end = center_indices[i : i + 3]
            k1 = float(center - start)
            k2 = float(end - center)
            if k1 > 0:
                filter_matrix[i][start:center] = (np.arange(start, center) - start) / k1
            if k2 > 0:
                filter_matrix[i][center:end] = (end - np.arange(center, end)) / k2

        self._mel_matrix = filter_matrix.T
        self._mel_matrix = self._sanitize(self._mel_matrix / self._safe_col_sum(self._mel_matrix))

        self._mel_inv_matrix = self._mel_matrix.T
        self._mel_inv_matrix = self._sanitize(self._mel_inv_matrix / self._safe_col_sum(self._mel_inv_matrix))

    # --- Public API ---

    def to_log_mels(self, spectrogram: np.ndarray) -> np.ndarray:
        """Convert a linear spectrogram to log mel-scale."""
        return self._sanitize(np.log(self._fuzz(spectrogram @ self._mel_matrix)))

    def from_log_mels(self, mel_spectrogram: np.ndarray) -> np.ndarray:
        """Convert a log mel-spectrogram back to linear scale."""
        return self._sanitize(np.exp(mel_spectrogram) @ self._mel_inv_matrix)

    def to_mels(self, spectrogram: np.ndarray) -> np.ndarray:
        """Convert a linear spectrogram to mel-scale (no log)."""
        return spectrogram @ self._mel_matrix

    def from_mels(self, mel_spectrogram: np.ndarray) -> np.ndarray:
        """Convert a mel-spectrogram back to linear scale (no log)."""
        return mel_spectrogram @ self._mel_inv_matrix

    # --- Private helpers ---

    @staticmethod
    def _safe_col_sum(x: np.ndarray) -> np.ndarray:
        s = np.sum(x, axis=0)
        s[s == 0] = 1.0
        return s

    @staticmethod
    def _fuzz(x: np.ndarray) -> np.ndarray:
        return x + 1e-7

    @staticmethod
    def _sanitize(x: np.ndarray) -> np.ndarray:
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        return x

    @staticmethod
    def _freq_to_bin(freq: float, sample_rate: int, spec_size: int) -> int:
        return int(math.floor((freq / (sample_rate / 2.0)) * spec_size))

    @staticmethod
    def _freq_to_mel(freq: float) -> float:
        return 2595.0 * math.log10(1.0 + freq / 700.0)

    @staticmethod
    def _mel_to_freq(mel_val: float) -> float:
        return 700.0 * (10.0 ** (mel_val / 2595.0) - 1.0)
