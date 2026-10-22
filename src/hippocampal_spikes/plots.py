"""Figures: waveforms, response pie chart, raster + PSTH, heatmap and pre/post bars."""
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, filtfilt
from scipy.stats import wilcoxon

from .analysis import cell_spike_times, compute_cell_psth, pre_post_rates, select_cells


def butter_highpass_filter(data, cutoff, fs, order=4):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='high', analog=False)
    y = filtfilt(b, a, data)
    return y

def plot_waveforms(pipe, time_vec, data_matrix, channel_idx, all_clusters, clusters_waveforms=None,
                   srate=30000.0, zoom_start_s=0.0, zoom_window_s=5.0, cutoff_hz=300.0):

    if clusters_waveforms is None:
        clusters_waveforms = all_clusters[:8]
    elif len(clusters_waveforms) > 8:
        print("[WARNING] More than 8 clusters selected for waveforms. Only the first 8 will be shown.")
        clusters_waveforms = clusters_waveforms[:8]

    # 1. Extract and filter the signal
    print(f"[*] Applying high-pass filter ({cutoff_hz} Hz) to channel {channel_idx}...")
    raw_signal = data_matrix[:, channel_idx]
    filtered_signal = butter_highpass_filter(raw_signal, cutoff_hz, srate)

    # 2. Set up the figure layout
    # Width is increased to 18 to fit 4 columns of waveforms without squeezing them
    fig = plt.figure(figsize=(18, 10))
    gs = GridSpec(3, 4, height_ratios=[2, 1, 1], hspace=0.5, wspace=0.3)

    ax_sig = fig.add_subplot(gs[0, :])

    # 8 subplots for the waveforms
    ax_w = [
        fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2]), fig.add_subplot(gs[1, 3]),
        fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1]), fig.add_subplot(gs[2, 2]), fig.add_subplot(gs[2, 3])
    ]

    # Generate the waveform subplot colors from the 'gray' colormap
    cmap = plt.get_cmap('gray', len(clusters_waveforms))
    waveform_colors = [cmap(i) for i in range(len(clusters_waveforms))]

    # For the continuous signal (which marks all clusters), use an auxiliary palette to tell them apart
    cmap_all = plt.get_cmap('gray', max(1, len(all_clusters)))

    cluster_color = {}
    for i, cid in enumerate(all_clusters):
        if cid in clusters_waveforms:
            idx = clusters_waveforms.index(cid)
            cluster_color[cid] = waveform_colors[idx]
        else:
            cluster_color[cid] = cmap_all(i % 20)

    # 3. Plot the filtered signal (overview)
    relative_time = time_vec - time_vec[0]
    zoom_end_s = zoom_start_s + zoom_window_s

    zoom_start_idx = int(zoom_start_s * srate)
    zoom_end_idx = int(zoom_end_s * srate)

    zoom_start_idx = max(0, min(zoom_start_idx, len(relative_time) - 1))
    zoom_end_idx = max(0, min(zoom_end_idx, len(relative_time)))

    ax_sig.plot(relative_time[zoom_start_idx:zoom_end_idx], filtered_signal[zoom_start_idx:zoom_end_idx], color='#333333', lw=0.5)

    if zoom_end_idx > zoom_start_idx:
        y_max_sig = np.max(np.abs(filtered_signal[zoom_start_idx:zoom_end_idx])) * 1.2
    else:
        y_max_sig = 100
    y_min_sig = -y_max_sig

    # 4. PART A: Mark ALL spikes on the continuous signal, along the bottom
    for i, cid in enumerate(all_clusters):
        color = cluster_color[cid]

        aligned_spike_times = cell_spike_times(pipe, cid) - time_vec[0]

        spikes_in_zoom = aligned_spike_times[(aligned_spike_times >= zoom_start_s) & (aligned_spike_times <= zoom_end_s)]

        # Draw only if the cell fired within this zoom window
        if len(spikes_in_zoom) > 0:
            # Stagger the height so triangles from different cells do not overlap exactly
            stagger_offset = (i % 8) * 0.05
            # Place them at the bottom of the signal, near y_min_sig
            marker_height = y_min_sig * (0.95 - stagger_offset)

            # marker='^' points up (toward the peak)
            ax_sig.scatter(spikes_in_zoom, np.ones_like(spikes_in_zoom) * marker_height,
                           marker='^', color=color, s=40, alpha=1, zorder=3, label=f'Cluster {cid}', edgecolors='black', linewidths=0.5)
        else:
            ax_sig.scatter([], [], marker='^', color=color, label=f'Cluster {cid}')

    # 5. PART B: Extract the waveforms of up to 8 clusters
    pre_samples = int(1.0 * (srate / 1000.0))  # 1 ms
    post_samples = int(2.0 * (srate / 1000.0))  # 2 ms
    wave_time_ms = np.linspace(-1.0, 2.0, pre_samples + post_samples)

    for i, cid in enumerate(clusters_waveforms):
        color = cluster_color[cid]

        aligned_spike_times = cell_spike_times(pipe, cid) - time_vec[0]

        waveforms = []
        for t_spike in aligned_spike_times:
            spike_idx = int(t_spike * srate)
            if spike_idx - pre_samples >= 0 and spike_idx + post_samples < len(filtered_signal):
                wave = filtered_signal[spike_idx - pre_samples : spike_idx + post_samples]
                waveforms.append(wave)

        ax_sub = ax_w[i]
        if waveforms:
            waveforms = np.array(waveforms)
            for w in waveforms:
                ax_sub.plot(wave_time_ms, w, color='gray', alpha=0.03, lw=0.5) # Very low alpha to avoid saturation

            mean_wave = np.mean(waveforms, axis=0)
            ax_sub.plot(wave_time_ms, mean_wave, color='black', lw=2.5)
            ax_sub.plot(wave_time_ms, mean_wave, color=color, lw=1.5, alpha=0.9)

            ax_sub.set_title(f"Cluster {cid} ({len(waveforms)} spikes)", fontsize=12, fontweight='bold', color='black')
        else:
            ax_sub.set_title(f"Cluster {cid} (0 spikes)", fontsize=12)

        ax_sub.set_xlim(-1.0, 2.0)
        ax_sub.set_ylim(-90, 50)

        # Put the "Time" label only on the bottom row (indices 4 to 7)
        if i >= 4:
            ax_sub.set_xlabel("Time (ms)", fontsize=11)
        # Put the "Amplitude" label only on the first column (indices 0 and 4)
        if i % 4 == 0:
            ax_sub.set_ylabel("Amplitude (µV)", fontsize=11)

        ax_sub.axhline(0, color='black', linestyle=':', lw=1, alpha=0.5)
        ax_sub.spines['top'].set_visible(False)
        ax_sub.spines['right'].set_visible(False)

    # Turn off the empty axes when there are fewer than 8 clusters
    for j in range(len(clusters_waveforms), 8):
        ax_w[j].axis('off')

    # Final formatting of the main plot
    ax_sig.set_title("High passed signal", fontsize=16, fontweight='bold', pad=15)
    ax_sig.set_xlabel("Time (sec)", fontsize=13)
    ax_sig.set_ylabel("Amplitude (µV)", fontsize=13)
    ax_sig.set_xlim(zoom_start_s, zoom_end_s)
    # Leave a +15% margin at the bottom so the triangles are not clipped
    ax_sig.set_ylim(-200, 100)
    ax_sig.axhline(0, color='gray', lw=0.5, zorder=0)
    ax_sig.spines['top'].set_visible(False)
    ax_sig.spines['right'].set_visible(False)

    # Adjust spacing to fit the legend on the right
    plt.tight_layout()
    plt.subplots_adjust(right=0.85)
    plt.show()


def plot_pie_chart(group_data, title):
    """
    Generate an individual pie chart for a specific condition.
    """
    fig, ax = plt.subplots(figsize=(8, 8))

    color_map = {
        'Increase': "#227222",
        'Decrease': "#902e2e",
        'No Response': '#cccccc'
    }

    labels = list(group_data.keys())
    values = [len(group_data[l]) for l in labels]
    colors = [color_map[l] for l in labels]

    filtered_labels = [l for l, v in zip(labels, values) if v > 0]
    filtered_values = [v for v in values if v > 0]
    filtered_colors = [c for c, v in zip(colors, values) if v > 0]

    def format_func(pct, allvals):
        absolute = int(np.round(pct/100.*np.sum(allvals)))
        return f"{absolute} cells\n({pct:.1f}%)" if pct > 0.5 else ""

    wedges, texts, autotexts = ax.pie(
        filtered_values, labels=filtered_labels, colors=filtered_colors,
        autopct=lambda pct: format_func(pct, filtered_values), startangle=90,
        textprops=dict(color="black", fontsize=12),
        wedgeprops=dict(edgecolor='white', linewidth=1.5, alpha=0.9)
    )

    for autotext in autotexts:
        autotext.set_fontweight('bold')
        autotext.set_color('white')

    for i, wedge in enumerate(wedges):
        if filtered_colors[i] == '#cccccc':
            autotexts[i].set_color('black')

    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    fig.suptitle("Neurons behavior", fontsize=16, y=0.98)

    plt.tight_layout()
    plt.show()


def combined_raster_psth(pipe, category_data, stim_on, window=2.0, stim_name='Stim', cell_type='All', custom_colors=None, binsize=0.05, sigma_smooth=3):
    """
    Generate a Raster Plot with the PSTH (firing rate) curve overlaid.

    binsize: duration of counting bins in seconds (default: 0.05 s = 50 ms).
    sigma_smooth: smoothing level applied to the black PSTH curve.
    """
    fig, ax = plt.subplots(figsize=(12, 7))

    if custom_colors is None:
        custom_colors = {
            63: 'green',
            59: 'blue'
        }

    # 1. Select cell IDs that belong to the requested response category.
    all_cells = select_cells(category_data, cell_type)

    if not all_cells:
        ax.text(0, len(stim_on)/2, f"No cells found in category '{cell_type}'",
                ha='center', va='center', fontsize=12, color='gray')
        ax.set_title(f"Spikes per Trial - {stim_name} Scenario\n({cell_type}: n=0)", fontsize=14, fontweight='bold', pad=25)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.show()
        return

    # 2. Assign a distinct color to each selected cell.
    cmap = plt.get_cmap('tab20', max(1, len(all_cells)))
    cell_color = {}
    for i, cid in enumerate(all_cells):
        if cid in custom_colors:
            cell_color[cid] = custom_colors[cid]
        else:
            cell_color[cid] = cmap(i % 20)

    # Precompute each cell's absolute spike-time train once, since it does not
    # depend on the trial being plotted (avoids redoing this len(stim_on) times per cell).
    spike_trains = {cid: cell_spike_times(pipe, cid) for cid in all_cells}

    plotted_cells = set()
    all_spikes_for_psth = []  # Store all aligned spikes for the population PSTH.

    # 3. Draw one raster row per trial.
    for t_idx, t0 in enumerate(stim_on):
        y_pos = t_idx + 1

        for cid in all_cells:
            color = cell_color[cid]
            absolute_spikes = spike_trains[cid]

            mask = (absolute_spikes >= t0 - window) & (absolute_spikes <= t0 + window)
            relative_spikes = (absolute_spikes[mask] - t0) * 1000.0  # Convert to milliseconds for plotting.

            if len(relative_spikes) > 0:
                # Use partially transparent tick marks so the PSTH remains visible.
                ax.scatter(relative_spikes, np.ones(len(relative_spikes)) * y_pos,
                           color=color, marker='|', s=180, alpha=0.6, linewidths=2.0, zorder=2)
                plotted_cells.add(cid)

                # Keep spike times in seconds for the PSTH calculation.
                spikes_for_calc = absolute_spikes[mask] - t0
                all_spikes_for_psth.extend(spikes_for_calc)

    # 4. Compute and plot the PSTH on a secondary y-axis.
    if all_spikes_for_psth:
        num_bins = int((window * 2) / binsize)
        bins = np.linspace(-window, window, num_bins + 1)

        counts, edges = np.histogram(all_spikes_for_psth, bins=bins)
        bin_centers_s = (edges[:-1] + edges[1:]) / 2.0
        bin_centers_ms = bin_centers_s * 1000.0  # Convert to milliseconds to align with the raster.

        # Normalize bin counts to firing rate (Hz).
        rate_hz = counts / (len(stim_on) * len(all_cells) * binsize)

        # Optionally smooth the firing-rate trace.
        smoothed_rate = gaussian_filter1d(rate_hz, sigma=sigma_smooth) if sigma_smooth > 0 else rate_hz

        # Create a secondary axis that shares the raster time axis.
        ax_psth = ax.twinx()

        # Overlay a thick black PSTH trace on the raster.
        ax_psth.plot(bin_centers_ms, smoothed_rate, color='black', linewidth=4, zorder=10)

        # Format the PSTH y-axis.
        ax_psth.set_ylabel("Activity (spikes/s)", fontsize=13, fontweight='bold', color='black')
        ax_psth.set_ylim(0, max(smoothed_rate) * 1.2)  # Leave 20% headroom above the trace.
        ax_psth.spines['top'].set_visible(False)
        ax_psth.spines['left'].set_visible(False)
        ax_psth.tick_params(axis='y', colors='black')

    # 5. Format axes and highlight the post-stimulus period.
    ax.axvspan(0, window * 1000, color='#f0f0f0', alpha=0.4, zorder=0)
    ax.axvline(0, color='#1f77b4', linestyle=':', linewidth=2, zorder=1)

    y_limit = len(stim_on) + 1
    ax.set_xlim(-window * 1000, window * 1000)
    ax.set_ylim(0.5, y_limit + 0.5)

    ax.set_yticks(range(1, len(stim_on) + 1))
    ax.set_yticklabels([f"Trial {i}" for i in range(1, len(stim_on) + 1)], fontsize=11)
    ax.set_ylabel("Trials", fontsize=13, fontweight='bold')

    # Include the number of selected cells in the title.
    title = f"Spikes per Trial w/ PSTH - {stim_name} Scenario\n({cell_type}: n={len(all_cells)} cells)"
    ax.set_title(title, fontsize=14, fontweight='bold', pad=25)
    ax.set_xlabel("Time (ms)", fontsize=12, fontweight='bold')
    ax.spines['top'].set_visible(False)

    # 6. Build a legend for displayed cells and the PSTH.
    legend_elements = [mlines.Line2D([], [], color=cell_color[cid], marker='|', linestyle='None',
                                  markersize=12, markeredgewidth=3, label=f'Cell {cid}')
                       for cid in sorted(list(plotted_cells))]

    # Add the population PSTH to the legend.
    legend_elements.insert(0, mlines.Line2D([], [], color='black', linewidth=3, label='Mean PSTH'))

    if legend_elements:
        if len(legend_elements) > 45: ncols = 4
        elif len(legend_elements) > 30: ncols = 3
        elif len(legend_elements) > 15: ncols = 2
        else: ncols = 1
        ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.10, 1),
                  title="Legend", fontsize=10, title_fontsize=11, ncol=ncols)

    plt.tight_layout()
    plt.subplots_adjust(right=0.75, top=0.85)
    plt.show()


def plot_zscore_heatmap(pipe, category_data, stim_on, window=2.0, cell_type='All',
                        title="Population Activity Heatmap", colormap='viridis',
                        binsize=0.05, sigma_smooth=3, vmin=-2.0, vmax=5.0):
    """
    Z-scored PSTH heatmap (one row per cell), filterable by response category.
    Each cell is z-scored against its own pre-stimulus baseline and rows are
    sorted by the latency of their post-stimulus peak.

    cell_type: 'All', 'Increase', 'Decrease' or 'No Response'
    """
    cells = select_cells(category_data, cell_type)

    if not cells:
        print(f"[WARNING] No cells in category '{cell_type}' for {title}.")
        return

    zscore_rows = []
    times = None
    for cid in cells:
        times, psth = compute_cell_psth(pipe, cid, stim_on, window, binsize, sigma_smooth)

        if np.sum(psth) == 0:
            continue

        baseline = psth[times < 0]
        mean_base, std_base = np.mean(baseline), np.std(baseline)

        if std_base > 0:
            z_psth = (psth - mean_base) / std_base
        else:
            std_global = np.std(psth)
            z_psth = (psth - mean_base) / std_global if std_global > 0 else np.zeros_like(psth)

        zscore_rows.append(z_psth)

    if not zscore_rows:
        print(f"[WARNING] No cell with valid activity for the heatmap ({title}).")
        return

    zscore_matrix = np.array(zscore_rows)

    # Sort rows by the time of the post-stimulus peak.
    peak_idx = np.argmax(zscore_matrix[:, times >= 0], axis=1)
    zscore_matrix = zscore_matrix[np.argsort(peak_idx)]
    n_rows = zscore_matrix.shape[0]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(zscore_matrix, aspect='auto', cmap=colormap, vmin=vmin, vmax=vmax,
                   extent=[-window, window, n_rows, 0])
    ax.axvline(0, color='white', linestyle='--', lw=2)

    ax.set_title(f"{title}\n(n={n_rows} cells)", fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel(f"Sorted cells ({cell_type})", fontsize=12)
    ax.set_ylim(n_rows, 0)

    cbar = plt.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Z-score (baseline)", fontsize=11)
    plt.tight_layout()
    plt.show()


def plot_statistical_comparison(pipe, category_data, stim_on, window=2.0, cell_type='All',
                                title="Firing Rate Comparison", fixed_ylim=None):
    """
    Bar plot of the mean firing rate before vs. after the stimulus, with a paired
    Wilcoxon signed-rank test across cells (mean +/- SEM).

    cell_type: 'All', 'Increase', 'Decrease' or 'No Response'
    fixed_ylim: fixes the upper Y limit so different plots share the same scale.
    """
    cells = select_cells(category_data, cell_type)

    if not cells:
        print(f"[WARNING] No cells found for {title}.")
        return

    rates_pre, rates_post = pre_post_rates(pipe, cells, stim_on, window)

    n = len(cells)
    mean_pre, mean_post = np.mean(rates_pre), np.mean(rates_post)
    sem_pre = np.std(rates_pre, ddof=1) / np.sqrt(n) if n > 1 else 0
    sem_post = np.std(rates_post, ddof=1) / np.sqrt(n) if n > 1 else 0

    try:
        stat, p_value = wilcoxon(rates_pre, rates_post, alternative='two-sided')
        if p_value < 0.001: annotation = "***"
        elif p_value < 0.01: annotation = "**"
        elif p_value < 0.05: annotation = "*"
        else: annotation = "ns"
    except ValueError:
        # All pre/post differences are zero.
        stat, p_value, annotation = 0.0, 1.0, "ns"

    print(f"\n{'='*40}")
    print(f" RESULTS: {title}")
    print(f"{'='*40}")
    print(f" -> Cells analyzed (n): {n}")
    print(f" -> Pre-stimulus mean:  {mean_pre:.3f} Hz (± {sem_pre:.3f} SEM)")
    print(f" -> Post-stimulus mean: {mean_post:.3f} Hz (± {sem_post:.3f} SEM)")
    print(f" -> Wilcoxon: stat={stat:.2f}, p-value={p_value:.4f} [{annotation}]")
    print(f"{'='*40}\n")

    fig, ax = plt.subplots(figsize=(6, 7))
    ax.bar(['Pre-stimulus', 'Post-stimulus'], [mean_pre, mean_post],
           yerr=[sem_pre, sem_post], color=["#7f7f7f", "#1f1f1f"], edgecolor='black',
           capsize=8, alpha=0.85, width=0.5, error_kw=dict(lw=2, capthick=2))

    # Significance bar placed above the tallest error bar.
    y_max = max(mean_pre + sem_pre, mean_post + sem_post)
    h = y_max * 0.1
    ax.plot([0, 0, 1, 1], [y_max + h*0.2, y_max + h, y_max + h, y_max + h*0.2], lw=1.5, color='black')
    ax.text(0.5, y_max + h * 1.1, annotation, ha='center', va='bottom', fontsize=14, fontweight='bold')

    ax.set_ylabel("Mean firing rate (spikes / s)", fontsize=12, fontweight='bold')
    ax.set_title(f"{title}\n({cell_type}: n={n} cells | p={p_value:.4f})",
                 fontsize=13, fontweight='bold', pad=25)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', labelsize=11)

    if fixed_ylim is not None:
        ax.set_ylim(0, fixed_ylim)
    else:
        ax.set_ylim(0, (y_max + h) * 1.3)

    plt.tight_layout()
    plt.show()
