#!/usr/bin/env python3
"""
Demo: Single Word Production Dutch – Full Pipeline
===================================================

Runs the complete pipeline end-to-end using a synthetic NWB dataset that
mirrors the real iBIDS structure. No external downloads required.

Usage:
    python demo.py
"""

import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def create_synthetic_bids(bids_root: Path, participants: list[str], n_channels: int = 10) -> None:
    """Create a minimal iBIDS dataset with synthetic NWB files."""
    from datetime import datetime
    from dateutil.tz import tzlocal
    from pynwb import NWBFile, NWBHDF5IO
    from pynwb.base import TimeSeries

    bids_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"participant_id": participants}).to_csv(
        bids_root / "participants.tsv", sep="\t", index=False
    )

    duration_s, eeg_sr, audio_sr = 5, 1024, 48000
    channel_names = [f"E{i+1}" for i in range(n_channels)]

    for pt in participants:
        ieeg_dir = bids_root / pt / "ieeg"
        ieeg_dir.mkdir(parents=True, exist_ok=True)

        nwbfile = NWBFile(
            session_description=f"Synthetic session for {pt}",
            identifier=f"{pt}_demo",
            session_start_time=datetime.now(tzlocal()),
        )
        nwbfile.add_acquisition(TimeSeries(
            name="iEEG",
            data=np.random.randn(eeg_sr * duration_s, n_channels).astype(np.float32),
            unit="V", rate=float(eeg_sr),
        ))
        t = np.linspace(0, duration_s, audio_sr * duration_s, endpoint=False)
        nwbfile.add_acquisition(TimeSeries(
            name="Audio",
            data=(np.sin(2 * np.pi * 440 * t) * 0.5).astype(np.float32),
            unit="V", rate=float(audio_sr),
        ))
        words = np.array([""] * (eeg_sr * duration_s))
        for i, w in enumerate(["hallo", "wereld", "ja", "nee", "dank"]):
            s = int((i * 0.8 + 0.5) * eeg_sr)
            words[s : min(s + int(0.4 * eeg_sr), len(words))] = w
        nwbfile.add_acquisition(TimeSeries(
            name="Stimulus", data=words.tolist(), unit="n/a", rate=float(eeg_sr),
        ))

        with NWBHDF5IO(str(ieeg_dir / f"{pt}_task-wordProduction_ieeg.nwb"), "w") as io:
            io.write(nwbfile)

        pd.DataFrame({"name": channel_names}).to_csv(
            ieeg_dir / f"{pt}_task-wordProduction_channels.tsv", sep="\t", index=False,
        )
        logger.info("  Created synthetic data for %s", pt)


def main():
    from single_word_production.extract_features import run_extraction
    from single_word_production.reconstruction import run_reconstruction

    base = Path(tempfile.mkdtemp(prefix="swpd_demo_"))
    bids_path = base / "SingleWordProductionDutch-iBIDS"
    feat_path = base / "features"
    result_path = base / "results"
    participants = ["sub-01", "sub-02"]

    logger.info("Demo output: %s\n", base)

    # Step 1: Create synthetic iBIDS dataset
    logger.info("=" * 60)
    logger.info("STEP 1/3: Creating synthetic iBIDS dataset")
    logger.info("=" * 60)
    create_synthetic_bids(bids_path, participants)

    # Step 2: Extract features
    logger.info("=" * 60)
    logger.info("STEP 2/3: Extracting high-gamma features")
    logger.info("=" * 60)
    run_extraction(bids_path=bids_path, output_path=feat_path)

    # Step 3: Reconstruct spectrograms
    logger.info("=" * 60)
    logger.info("STEP 3/3: Reconstructing spectrograms (PCA + Linear Regression)")
    logger.info("=" * 60)
    results = run_reconstruction(
        feat_path=feat_path, result_path=result_path, participants=participants,
    )

    # Summary
    logger.info("=" * 60)
    logger.info("RESULTS")
    logger.info("=" * 60)
    corr = results["correlations"]
    for i, pt in enumerate(participants):
        logger.info("  %s  mean r = %.4f", pt, np.mean(corr[i]))
    logger.info("  Overall mean r = %.4f", np.mean(corr))
    logger.info("  Explained variance: %.1f%%", np.mean(results["explained_variance"]) * 100)
    logger.info("")
    logger.info("Features:  %s", feat_path)
    logger.info("Results:   %s", result_path)
    logger.info("Done!")


if __name__ == "__main__":
    main()
