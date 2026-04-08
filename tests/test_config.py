"""Tests for config module."""

from pathlib import Path

from single_word_production.config import (
    DEFAULT_BIDS_PATH,
    DEFAULT_FEATURES_PATH,
    DEFAULT_RESULTS_PATH,
    PARTICIPANT_IDS,
    WINDOW_LENGTH,
    FRAMESHIFT,
    EEG_SAMPLE_RATE,
    TARGET_AUDIO_SAMPLE_RATE,
    NUM_FOLDS,
    NUM_PCA_COMPONENTS,
    NUM_MEL_FILTERS,
)


class TestConfigValues:
    def test_paths_are_path_objects(self):
        assert isinstance(DEFAULT_BIDS_PATH, Path)
        assert isinstance(DEFAULT_FEATURES_PATH, Path)
        assert isinstance(DEFAULT_RESULTS_PATH, Path)

    def test_participant_ids(self):
        assert len(PARTICIPANT_IDS) == 10
        assert PARTICIPANT_IDS[0] == "sub-01"
        assert PARTICIPANT_IDS[-1] == "sub-10"

    def test_signal_params(self):
        assert WINDOW_LENGTH == 0.05
        assert FRAMESHIFT == 0.01
        assert EEG_SAMPLE_RATE == 1024
        assert TARGET_AUDIO_SAMPLE_RATE == 16000

    def test_reconstruction_params(self):
        assert NUM_FOLDS == 10
        assert NUM_PCA_COMPONENTS == 50
        assert NUM_MEL_FILTERS == 23
