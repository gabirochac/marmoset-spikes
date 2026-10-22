# Marmoset Hippocampal Spikes

Electrophysiology analysis pipeline used in the master's thesis:

**Vigilance responses and hippocampal activity induced by auditory and visual stimuli in marmosets (*Callithrix jacchus*)**

This repository contains the code to detect and sort spikes from extracellular hippocampal recordings and to analyze neuronal responses to stimuli (raster plots, PSTHs, and response-based neuron classification).

## Overview

The workflow is split into two notebooks:

| Notebook | What it does |
|---|---|
| [`notebooks/sorting.ipynb`](notebooks/sorting.ipynb) | Loads the Open Ephys recording, aligns TTL events, runs multichannel spike sorting (based on Wave_clus), lets you interactively select valid clusters, and saves the results to `notebooks/results/`. |
| [`notebooks/figures.ipynb`](notebooks/figures.ipynb) | Loads the saved results (no need to re-run the sorting) and generates the figures: neuron classification (increase / decrease / no response), raster + PSTH, and waveforms. |

### Analysis steps

* Reading Open Ephys data (`open-ephys-python-tools`)
* Stimulus alignment using TTL events
* Filtering and spike detection (300–3000 Hz band-pass)
* Spike sorting with wavelets and hierarchical clustering, inspired by [Wave_clus](https://doi.org/10.1016/B978-0-12-815320-4.00013-1) (Chaure, Rey & Quian Quiroga, 2018)
* Interactive selection of valid clusters (Jupyter widgets)
* Pre- vs. post-stimulus firing rate analysis (Wilcoxon test)
* Combined raster and PSTH plots

## Installation

Requires Python 3 and Jupyter.

```bash
git clone https://github.com/<username>/marmoset-hippocampal-spikes.git
cd marmoset-hippocampal-spikes

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Main dependencies: `numpy`, `pandas`, `matplotlib`, `scipy`, `statsmodels`, `PyWavelets`, `ipywidgets`, and `open-ephys-python-tools`.

## Usage

1. **Set the data path** in the "Open the Open Ephys recording" cell of `sorting.ipynb`. The current path points to a local folder; replace it with the directory of your recording:

   ```python
   dir = r"path/to/your/open_ephys_recording"
   ```

2. **Run `sorting.ipynb`** from top to bottom. When you reach the cluster selection step, tick the valid clusters and click the confirm button before running the following cells. At the end, the notebook writes `notebooks/results/som_aversivo_sorted.npz`.

3. **Run `figures.ipynb`** to generate the figures from that file.

> Run the notebooks from inside the `notebooks/` folder, since `figures.ipynb` looks for the results in `results/` relative to the notebook.

## Repository structure

```text
notebooks/
├── sorting.ipynb    # loading, TTL alignment, and spike sorting
├── figures.ipynb    # PSTHs, rasters, and figures
└── results/         # sorting output (generated locally, git-ignored)
requirements.txt
```

## Data

Raw data (`.continuous`, `.dat`, `.oebin`, etc.) and intermediate results (`*.npy`, `notebooks/results/`) are **not** version-controlled because of their size. Please contact the author for information on data access.

## Author

**Gabriele Rocha de Carvalho**

## Citation

If this code is useful for your work, please cite the thesis:

> Rocha de Carvalho, G. *Vigilance responses and hippocampal activity induced by auditory and visual stimuli in marmosets (Callithrix jacchus)*. Master's thesis.
