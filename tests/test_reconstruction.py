"""Tests for reconstruction module."""

import numpy as np
import pytest

from single_word_production.reconstruction import create_audio


class TestCreateAudio:
    def test_output_dtype(self):
        spec = np.random.rand(50, 23)
        result = create_audio(spec, audio_sr=16000)
        assert result.dtype == np.int16

    def test_output_not_empty(self):
        spec = np.random.rand(50, 23)
        result = create_audio(spec, audio_sr=16000)
        assert len(result) > 0

    def test_output_range(self):
        spec = np.random.rand(50, 23)
        result = create_audio(spec, audio_sr=16000)
        assert np.max(np.abs(result)) <= 32767
