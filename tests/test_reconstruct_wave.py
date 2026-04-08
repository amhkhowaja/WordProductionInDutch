"""Tests for reconstruct_wave module."""

import numpy as np
import pytest

from single_word_production.reconstruct_wave import stft, istft, reconstruct_wav


class TestSTFT:
    def test_output_shape(self):
        signal = np.random.rand(4096)
        result = stft(signal, fftsize=1024, overlap=4)
        assert result.shape[1] == 513  # fftsize/2 + 1

    def test_output_is_complex(self):
        signal = np.random.rand(4096)
        result = stft(signal, fftsize=1024, overlap=4)
        assert np.iscomplexobj(result)

    def test_empty_signal_returns_empty(self):
        signal = np.array([])
        result = stft(signal, fftsize=1024, overlap=4)
        assert result.shape[0] == 0


class TestISTFT:
    def test_output_length(self):
        signal = np.random.rand(4096)
        X = stft(signal, fftsize=1024, overlap=4)
        reconstructed = istft(X, overlap=4)
        assert len(reconstructed) > 0

    def test_roundtrip_preserves_shape(self):
        signal = np.random.rand(4096)
        X = stft(signal, fftsize=1024, overlap=4)
        reconstructed = istft(X, overlap=4)
        # Reconstructed should be close in length to original
        assert abs(len(reconstructed) - len(signal)) < 1024


class TestReconstructWav:
    def test_output_is_real(self):
        spec = np.random.rand(20, 513)
        result = reconstruct_wav(spec, 20 * 513, fftsize=1024, overlap=4, num_iterations=2)
        assert np.isrealobj(result)

    def test_output_not_all_zeros(self):
        spec = np.random.rand(20, 513) + 0.1
        result = reconstruct_wav(spec, 20 * 513, fftsize=1024, overlap=4, num_iterations=2)
        assert np.any(result != 0)

    def test_deterministic_with_seed(self):
        spec = np.random.rand(10, 513)
        np.random.seed(42)
        r1 = reconstruct_wav(spec, 10 * 513, fftsize=1024, overlap=4, num_iterations=3)
        np.random.seed(42)
        r2 = reconstruct_wav(spec, 10 * 513, fftsize=1024, overlap=4, num_iterations=3)
        np.testing.assert_array_equal(r1, r2)
