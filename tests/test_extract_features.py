"""Tests for feature extraction functions."""

import numpy as np
import pytest

from single_word_production.extract_features import (
    extract_high_gamma,
    stack_features,
    downsample_labels,
    extract_mel_spectrogram,
    build_name_vector,
)


class TestExtractHighGamma:
    def test_output_shape(self):
        sr = 1024
        duration = 2  # seconds
        n_channels = 5
        data = np.random.randn(sr * duration, n_channels)
        result = extract_high_gamma(data, sr, window_length=0.05, frameshift=0.01)
        expected_windows = int(np.floor((sr * duration - 0.05 * sr) / (0.01 * sr)))
        assert result.shape == (expected_windows, n_channels)

    def test_output_non_negative(self):
        """Hilbert envelope should be non-negative."""
        data = np.random.randn(2048, 3)
        result = extract_high_gamma(data, 1024)
        assert np.all(result >= 0)


class TestStackFeatures:
    def test_output_shape(self):
        features = np.random.rand(100, 10)
        stacked = stack_features(features, model_order=4, step_size=5)
        expected_rows = 100 - 2 * 4 * 5
        expected_cols = 10 * (2 * 4 + 1)
        assert stacked.shape == (expected_rows, expected_cols)

    def test_small_input(self):
        features = np.random.rand(50, 5)
        stacked = stack_features(features, model_order=2, step_size=3)
        expected_rows = 50 - 2 * 2 * 3
        assert stacked.shape[0] == expected_rows


class TestDownsampleLabels:
    def test_output_length(self):
        sr = 1024
        labels = np.array(["word"] * (sr * 2))
        result = downsample_labels(labels, sr)
        expected = int(np.floor((len(labels) - 0.05 * sr) / (0.01 * sr)))
        assert len(result) == expected

    def test_uniform_labels(self):
        sr = 1024
        labels = np.array(["hello"] * (sr * 1))
        result = downsample_labels(labels, sr)
        decoded = [r.decode() if isinstance(r, bytes) else r for r in result]
        assert all("hello" in d for d in decoded)


class TestExtractMelSpectrogram:
    def test_output_shape(self):
        sr = 16000
        audio = np.random.randn(sr * 2).astype(np.int16)
        result = extract_mel_spectrogram(audio, sr, num_filters=23)
        expected_windows = int(np.floor((len(audio) - 0.05 * sr) / (0.01 * sr)))
        assert result.shape == (expected_windows, 23)

    def test_no_nan(self):
        sr = 16000
        audio = np.random.randn(sr).astype(np.int16)
        result = extract_mel_spectrogram(audio, sr)
        assert not np.any(np.isnan(result))


class TestBuildNameVector:
    def test_output_length(self):
        electrodes = np.array([["E1"], ["E2"], ["E3"]])
        names = build_name_vector(electrodes, model_order=4)
        assert len(names) == 3 * (2 * 4 + 1)

    def test_contains_temporal_labels(self):
        electrodes = np.array([["Ch1"]])
        names = build_name_vector(electrodes, model_order=2)
        name_list = list(names)
        assert any("T-2" in n for n in name_list)
        assert any("T0" in n for n in name_list)
        assert any("T2" in n for n in name_list)
