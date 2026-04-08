"""Tests for MelFilterBank."""

import numpy as np
import pytest

from single_word_production.mel_filter_bank import MelFilterBank


@pytest.fixture
def mfb():
    """Standard mel filter bank: 401 spec bins, 23 mels, 16kHz."""
    return MelFilterBank(401, 23, 16000)


class TestMelFilterBankInit:
    def test_matrix_shapes(self, mfb):
        assert mfb._mel_matrix.shape == (401, 23)
        assert mfb._mel_inv_matrix.shape == (23, 401)

    def test_no_nan_in_matrices(self, mfb):
        assert not np.any(np.isnan(mfb._mel_matrix))
        assert not np.any(np.isnan(mfb._mel_inv_matrix))


class TestToMels:
    def test_output_shape(self, mfb):
        spec = np.random.rand(100, 401)
        result = mfb.to_mels(spec)
        assert result.shape == (100, 23)

    def test_zeros_input(self, mfb):
        spec = np.zeros((10, 401))
        result = mfb.to_mels(spec)
        assert np.allclose(result, 0.0)


class TestToLogMels:
    def test_output_shape(self, mfb):
        spec = np.random.rand(50, 401) + 0.1
        result = mfb.to_log_mels(spec)
        assert result.shape == (50, 23)

    def test_no_nan_or_inf(self, mfb):
        spec = np.random.rand(50, 401)
        result = mfb.to_log_mels(spec)
        assert not np.any(np.isnan(result))
        assert not np.any(np.isinf(result))


class TestRoundTrip:
    def test_mel_roundtrip_preserves_shape(self, mfb):
        spec = np.random.rand(30, 401)
        mels = mfb.to_mels(spec)
        recovered = mfb.from_mels(mels)
        assert recovered.shape == spec.shape

    def test_log_mel_roundtrip_preserves_shape(self, mfb):
        spec = np.random.rand(30, 401) + 0.1
        log_mels = mfb.to_log_mels(spec)
        recovered = mfb.from_log_mels(log_mels)
        assert recovered.shape == spec.shape


class TestHelpers:
    def test_freq_to_mel_zero(self):
        assert MelFilterBank._freq_to_mel(0) == 0.0

    def test_mel_to_freq_zero(self):
        assert MelFilterBank._mel_to_freq(0) == 0.0

    def test_mel_freq_roundtrip(self):
        freq = 1000.0
        mel_val = MelFilterBank._freq_to_mel(freq)
        recovered = MelFilterBank._mel_to_freq(mel_val)
        assert abs(recovered - freq) < 1e-6

    def test_sanitize_handles_nan_inf(self):
        x = np.array([np.nan, np.inf, -np.inf, 1.0])
        result = MelFilterBank._sanitize(x)
        np.testing.assert_array_equal(result, [0.0, 0.0, 0.0, 1.0])
