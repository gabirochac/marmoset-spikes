# Marmoset Hippocampal Spikes

Electrophysiology analysis pipeline used in the master's thesis:

**Vigilance responses and hippocampal activity induced by auditory and visual stimuli in marmosets (*Callithrix jacchus*)**

This repository contains the code to detect and sort spikes from extracellular hippocampal recordings and to analyze neuronal responses to stimuli (raster plots, PSTHs, and response-based neuron classification).

## Overview

The analysis code lives in the [`hippocampal_spikes`](src/hippocampal_spikes) package, and a single notebook, [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb), sets the parameters and calls it. The notebook runs top to bottom:

1. Loads the Open Ephys recording and aligns the TTL events.
2. Runs multichannel spike sorting (based on Wave_clus) and lets you interactively select valid clusters.
3. Generates the figures: neuron classification (increase / decrease / no response), raster + PSTH, population heatmap, pre vs. post firing-rate bars, and waveforms.

### Analysis steps

* Reading Open Ephys data (`open-ephys-python-tools`)
* Stimulus alignment using TTL events
* Filtering and spike detection (300–3000 Hz band-pass)
* Spike sorting with wavelets and hierarchical clustering, inspired by [Wave_clus](https://doi.org/10.1016/B978-0-12-815320-4.00013-1) (Chaure, Rey & Quian Quiroga, 2018)
* Interactive selection of valid clusters (Jupyter widgets)
* Pre- vs. post-stimulus firing rate analysis (Wilcoxon test)
* Combined raster and PSTH plots, z-scored population heatmap, and pre/post firing-rate bar plot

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

1. **Set the parameters** in the "Configuration" cell of `notebooks/analysis.ipynb`. At minimum, point `DATA_DIR` to the folder of your recording:

   ```python
   DATA_DIR = r"path/to/your/open_ephys_recording"
   ```

   The same cell holds the channels, sampling rate, spike-sorting parameters, and the time windows used by the figures.

2. **Run the notebook** from top to bottom. When you reach the cluster selection step, tick the valid clusters and click the confirm button before running the following cells. The figures use the clusters you selected.

## Repository structure

```text
src/hippocampal_spikes/
├── recording.py   # Open Ephys loading, TTL alignment, segment extraction
├── sorting.py     # WaveClusPipeline (detection, wavelets, clustering)
├── selector.py    # interactive cluster selection widget
├── analysis.py    # spike trains, PSTH, neuron classification, pre/post rates
└── plots.py       # waveforms, pie chart, raster + PSTH, heatmap, bar plot
notebooks/
└── analysis.ipynb # configuration and calls to the package
requirements.txt
```

## Data

Raw data (`.continuous`, `.dat`, `.oebin`, etc.) and intermediate results (`*.npy`) are **not** version-controlled because of their size. Please contact the author for information on data access.

## Author

**Gabriele Rocha de Carvalho**

## Citation

If this code is useful for your work, please cite the thesis:

> Rocha de Carvalho, G. *Vigilance responses and hippocampal activity induced by auditory and visual stimuli in marmosets (Callithrix jacchus)*. Master's thesis.
