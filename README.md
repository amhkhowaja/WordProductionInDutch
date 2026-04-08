# Single Word Production Dutch

Neural decoding pipeline for reconstructing speech spectrograms from intracranial EEG (iEEG) recordings. Based on the dataset and methods described in:

- **Dataset**: [SingleWordProductionDutch on OSF](https://osf.io/nrgx6/)
- **Article**: [Verwoert et al., 2022 – Scientific Data](https://www.nature.com/articles/s41597-022-01542-9)

## Overview

This pipeline:
1. Reads intracranial EEG data in NWB format from the iBIDS dataset
2. Extracts high-gamma band envelope features from the neural signals
3. Reconstructs mel-scaled spectrograms using PCA + Linear Regression (10-fold CV)
4. Synthesizes audio waveforms from spectrograms using the Griffin-Lim algorithm
5. Visualizes correlation results and spectrogram comparisons

## Project Structure

```
SingleWordProductionDutch/
├── src/
│   └── single_word_production/
│       ├── __init__.py
│       ├── config.py                # Centralized paths and parameters
│       ├── extract_features.py      # Feature extraction from NWB data
│       ├── mel_filter_bank.py       # Mel-scaled filter bank
│       ├── reconstruct_wave.py      # Griffin-Lim waveform reconstruction
│       ├── reconstruction.py        # PCA + Linear Regression pipeline
│       └── visualize.py             # Result plotting
├── tests/
│   ├── test_config.py
│   ├── test_extract_features.py
│   ├── test_mel_filter_bank.py
│   ├── test_reconstruct_wave.py
│   └── test_reconstruction.py
├── demo.py                          # Demo with synthetic data
├── pyproject.toml                   # Build config and dependencies
├── LICENSE
└── README.md
```

## Requirements

- Python >= 3.9
- numpy >= 1.24
- scipy >= 1.10
- scikit-learn >= 1.2
- pandas >= 1.5
- pynwb >= 2.3
- matplotlib >= 3.6

## Installation

```bash
# Clone the repository
git clone https://github.com/amhkhowaja/WordProductionInDutch.git
cd WordProductionInDutch

# Install in editable mode (recommended for development)
pip install -e ".[dev]"
```

## Dataset Setup

Download the iBIDS dataset from [OSF](https://osf.io/nrgx6/) and place it in the project root:

```
SingleWordProductionDutch/
└── SingleWordProductionDutch-iBIDS/
    ├── participants.tsv
    ├── sub-01/
    │   └── ieeg/
    │       ├── sub-01_task-wordProduction_ieeg.nwb
    │       └── sub-01_task-wordProduction_channels.tsv
    ├── sub-02/
    │   └── ...
    └── ...
```

Alternatively, pass a custom path via `--bids-path`.

## Usage

### Quick Demo (no dataset required)

```bash
python demo.py
```

This runs the full pipeline on synthetic data to verify your installation.

### Full Pipeline

#### Step 1: Extract Features

```bash
# Using default paths
swpd-extract

# Using custom paths
swpd-extract --bids-path /path/to/iBIDS --output-path /path/to/features
```

Outputs per participant in `./features/`:
- `sub-XX_feat.npy` – Stacked high-gamma features
- `sub-XX_spec.npy` – Log mel spectrogram
- `sub-XX_procWords.npy` – Downsampled word labels
- `sub-XX_feat_names.npy` – Electrode name vector
- `sub-XX_orig_audio.wav` – Downsampled original audio

#### Step 2: Reconstruct Spectrograms

```bash
# Using default paths
swpd-reconstruct

# Using custom paths
swpd-reconstruct --feat-path /path/to/features --result-path /path/to/results
```

Outputs per participant in `./results/`:
- `sub-XX_predicted_spec.npy` – Reconstructed spectrogram
- `sub-XX_predicted.wav` – Synthesized audio from reconstruction
- `sub-XX_orig_synthesized.wav` – Synthesized audio from original spectrogram
- `linearResults.npy` – Correlation results (participants × folds × spectral bins)
- `randomResults.npy` – Random baseline correlations
- `explainedVariance.npy` – PCA explained variance per fold

#### Step 3: Visualize Results

```bash
# Using default paths
swpd-visualize

# Custom participant and paths
swpd-visualize --participant sub-06 --feat-path ./features --result-path ./results
```

Generates in `./results/`:
- `results.png` – Bar chart + spectral bin correlation curves
- `spec_example.png/pdf` – Original vs reconstructed spectrogram
- `wav_example.png/pdf` – Original vs reconstructed waveform

### Python API

```python
from pathlib import Path
from single_word_production.extract_features import run_extraction
from single_word_production.reconstruction import run_reconstruction

# Extract features
run_extraction(
    bids_path=Path("./SingleWordProductionDutch-iBIDS"),
    output_path=Path("./features"),
)

# Reconstruct spectrograms
results = run_reconstruction(
    feat_path=Path("./features"),
    result_path=Path("./results"),
    participants=["sub-01", "sub-02"],  # optional subset
)
print(f"Mean correlation: {results['correlations'].mean():.4f}")
```

## Running Tests

```bash
# Run all tests
pytest

# With coverage
pytest --cov=single_word_production --cov-report=term-missing

# Run specific test file
pytest tests/test_mel_filter_bank.py -v
```

## Key Changes from Original Repository

| Issue | Original | Refactored |
|---|---|---|
| Hardcoded relative paths | `r'./features'` | Configurable via `config.py` + CLI args |
| No package structure | Flat scripts | Proper `src/` layout with `pyproject.toml` |
| Deprecated `np.float` | `np.float(...)` | `float(...)` |
| Deprecated `scipy.hanning` | `scipy.hanning(...)` | `scipy.signal.windows.hann(...)` |
| Deprecated `scipy.zeros/real` | `scipy.zeros(...)` | `np.zeros(...)` / `np.real(...)` |
| `scipy.stats.mode` API change | `mode()[0][0]` | `mode(keepdims=False).mode` |
| Deprecated `np.int16()` cast | `np.int16(x)` | `np.array(x, dtype=np.int16)` |
| No CLI interface | Edit scripts | `argparse` + entry points |
| No logging | `print()` | `logging` module |
| No tests | — | `pytest` test suite |
| NWB file handle leak | Manual `io.close()` | `with` context manager |

## License

MIT License – see [LICENSE](LICENSE) for details.

## Citation

If you use this code or dataset, please cite:

> Verwoert, M., Ottenhoff, M.C., Goulis, S. et al. Dataset of Speech Production in intracranial Electroencephalography. Sci Data 9, 434 (2022). https://doi.org/10.1038/s41597-022-01542-9
