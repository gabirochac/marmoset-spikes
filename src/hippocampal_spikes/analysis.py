"""Spike-train helpers, PSTHs, response classification and statistics."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import wilcoxon


def cell_spike_times(pipe, cid):
    """Absolute spike times (s) of cluster `cid`."""
    spike_indices = np.where(pipe.labels == cid)[0]
    return pipe.time[pipe.spike_times[spike_indices]]


def relative_spike_times(absolute_spikes, stim_on, window):
    """Spike times (s) relative to each stimulus onset, within +/- `window`, pooled over trials."""
    relative = []
    for t0 in stim_on:
        mask = (absolute_spikes >= t0 - window) & (absolute_spikes <= t0 + window)
        relative.extend(absolute_spikes[mask] - t0)
    return np.array(relative)


def select_cells(category_data, cell_type='All'):
    """Sorted unique cell IDs of a response category ('All' for every category)."""
    selected = []
    for key, id_list in category_data.items():
        if cell_type == 'All' or cell_type.lower() in key.lower():
            selected.extend(id_list)
    return sorted(set(selected))


def compute_cell_psth(pipe, cid, stim_on, window=2.0, binsize=0.05, sigma_smooth=3):
    """Smoothed PSTH (Hz) of one cell, from -window to +window around stim_on."""
    relative_spikes = relative_spike_times(cell_spike_times(pipe, cid), stim_on, window)

    num_bins = int((window * 2) / binsize)
    bins = np.linspace(-window, window, num_bins + 1)

    counts, edges = np.histogram(relative_spikes, bins=bins)
    bin_centers = (edges[:-1] + edges[1:]) / 2.0

    if len(stim_on) > 0 and binsize > 0:
        rate_hz = counts / (len(stim_on) * binsize)
    else:
        rate_hz = np.zeros_like(counts, dtype=float)

    if sigma_smooth > 0:
        rate_hz = gaussian_filter1d(rate_hz, sigma=sigma_smooth)

    return bin_centers, rate_hz


def pre_post_rates(pipe, cells, stim_on, window):
    """Per-cell mean firing rate (Hz) in the `window` before and after the stimulus."""
    num_trials = len(stim_on)
    rates_pre, rates_post = [], []

    for cid in cells:
        absolute_spikes = cell_spike_times(pipe, cid)

        count_pre = 0
        count_post = 0
        for t0 in stim_on:
            count_pre += np.sum((absolute_spikes >= t0 - window) & (absolute_spikes < t0))
            count_post += np.sum((absolute_spikes >= t0) & (absolute_spikes <= t0 + window))

        # Hz = total spikes / (trials * window duration)
        rates_pre.append(count_pre / (num_trials * window))
        rates_post.append(count_post / (num_trials * window))

    return np.array(rates_pre), np.array(rates_post)


def categorize_and_list_neurons(pipe, valid_clusters, stim_on, window=5.0, binsize=0.25, alpha=0.05, threshold_hz_change=0.1):

    group_results = {
        'Increase': [],
        'Decrease': [],
        'No Response': []
    }

    num_trials = len(stim_on)
    num_bins = int(window / binsize)

    bins_pre = np.linspace(-window, 0, num_bins + 1)
    bins_pos = np.linspace(0, window, num_bins + 1)

    for cid in valid_clusters:
        absolute_spikes = cell_spike_times(pipe, cid)
        relative_spikes = relative_spike_times(absolute_spikes, stim_on, window)

        psth_pre_counts, _ = np.histogram(relative_spikes, bins=bins_pre)
        psth_pos_counts, _ = np.histogram(relative_spikes, bins=bins_pos)

        psth_pre_hz = psth_pre_counts / (num_trials * binsize)
        psth_pos_hz = psth_pos_counts / (num_trials * binsize)

        mean_pre = np.mean(psth_pre_hz)
        mean_pos = np.mean(psth_pos_hz)

        if mean_pre == 0 and mean_pos == 0:
            group_results['No Response'].append(cid)
            continue

        differences = psth_pos_hz - psth_pre_hz
        if np.all(differences == 0):
            group_results['No Response'].append(cid)
            continue

        try:
            stat, p_value = wilcoxon(psth_pre_hz, psth_pos_hz, alternative='two-sided')

            if p_value < alpha:
                if mean_pos > mean_pre:
                    group_results['Increase'].append(cid)
                else:
                    group_results['Decrease'].append(cid)
            else:
                 if mean_pre > 0:
                     relative_change = (mean_pos - mean_pre) / mean_pre
                     if relative_change >= threshold_hz_change:
                         group_results['Increase'].append(cid)
                     elif relative_change <= -threshold_hz_change:
                         group_results['Decrease'].append(cid)
                     else:
                         group_results['No Response'].append(cid)
                 elif mean_pos > 0 and mean_pre == 0:
                      group_results['Increase'].append(cid)
                 elif mean_pre > 0 and mean_pos == 0:
                      group_results['Decrease'].append(cid)
                 else:
                     group_results['No Response'].append(cid)

        except ValueError:
             if mean_pre > 0:
                 relative_change = (mean_pos - mean_pre) / mean_pre
                 if relative_change >= threshold_hz_change:
                     group_results['Increase'].append(cid)
                 elif relative_change <= -threshold_hz_change:
                     group_results['Decrease'].append(cid)
                 else:
                     group_results['No Response'].append(cid)
             elif mean_pos > 0 and mean_pre == 0:
                  group_results['Increase'].append(cid)
             else:
                 group_results['No Response'].append(cid)

    return group_results
