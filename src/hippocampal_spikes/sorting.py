"""Multichannel spike sorting based on Wave_clus."""
import matplotlib.pyplot as plt
import numpy as np
import pywt
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.signal import ellip, filtfilt
from statsmodels.stats.diagnostic import lilliefors


class WaveClusPipeline:
    """
    Spike sorting mutichannel pipeline based on the algorithm Wave_clus
    (Chaure, Rey & Quian Quiroga, 2018).
    """
    def __init__(self, params=None):
        if params is None:
            params = {}

        self.sr = params.get('sr', 30000)
        self.detection = params.get('detection', 'neg')

        # Band-pass filtering parameters for sorting and detection.
        self.fmin = params.get('detect_fmin', 300)
        self.fmax = params.get('detect_fmax', 3000)
        self.filter_order = params.get('sort_order', 2)
        self.detect_order = params.get('detect_order', 4)

        # Threshold-based spike-detection parameters.
        self.stdmin = params.get('stdmin', 5.0)
        self.stdmax = params.get('stdmax', 15.0)
        self.ref_ms = params.get('ref_ms', 1.5)

        # Waveform samples retained before and after each detected peak.
        self.w_pre = params.get('w_pre', 20)
        self.w_post = params.get('w_post', 44)
        self.total_samples = self.w_pre + self.w_post

        # Parameters controlling automated cluster selection.
        self.N_inc = params.get('N_inc', 15)
        self.thr_border = params.get('thr_border', 0.4)
        self.kO = params.get('kO', 0.9)

        # Initialize result attributes safely before processing.
        self.spikes = np.array([])
        self.spike_times = np.array([])
        self.features = np.array([])
        self.selected_features = np.array([])
        self.labels = np.array([])
        self.n_channels = 1

    # ==========================================
    # 1. LOAD EXTERNAL MULTICHANNEL DATA
    # ==========================================
    def set_data(self, data_matrix, time=None):
        """
        Accept a 1-D signal (samples,) or a 2-D matrix (samples, channels).
        """
        self.raw_signal = np.asarray(data_matrix)
        if self.raw_signal.ndim == 1:
            self.raw_signal = self.raw_signal.reshape(-1, 1)

        self.n_channels = self.raw_signal.shape[1]

        if time is not None:
            self.time = np.asarray(time)
        else:
            self.time = np.arange(len(self.raw_signal)) / self.sr

        print(f"[*] Data loaded: {len(self.raw_signal)} samples distributed across {self.n_channels} channels.")

    # ==========================================
    # 2. FILTERING FOR 2-D SIGNAL MATRICES
    # ==========================================
    def _bandpass_filter(self, x, order):
        nyq = self.sr / 2.0
        Wn = [self.fmin / nyq, self.fmax / nyq]
        b, a = ellip(order, 0.1, 40, Wn, btype='bandpass')
        # Filter along rows so each channel is processed over time.
        return filtfilt(b, a, x, axis=0)

    # ==========================================
    # 3. UNIFIED SPIKE DETECTION AND ALIGNMENT
    # ==========================================
    def detect_and_align(self):
        if not hasattr(self, 'raw_signal') or len(self.raw_signal) == 0:
            print("[ERROR] Raw signal not found or empty. Run set_data first.")
            return np.array([])

        print("Filtering signals and estimating noise...")
        self.xf_sort = np.zeros_like(self.raw_signal)
        self.xf_detect = np.zeros_like(self.raw_signal)
        self.thr = np.zeros(self.n_channels)
        self.sigma_n_array = np.zeros(self.n_channels)

        global_crossings = []

        for c in range(self.n_channels):
            self.xf_sort[:, c] = self._bandpass_filter(self.raw_signal[:, c], self.filter_order)
            self.xf_detect[:, c] = self._bandpass_filter(self.raw_signal[:, c], self.detect_order)

            self.sigma_n_array[c] = np.median(np.abs(self.xf_detect[:, c])) / 0.6745
            self.thr[c] = self.stdmin * self.sigma_n_array[c]

            if self.detection == 'neg':
                cross = np.where(self.xf_detect[:, c] < -self.thr[c])[0]
            else:
                cross = np.where(self.xf_detect[:, c] > self.thr[c])[0]
            global_crossings.append(cross)

        all_crossings = np.sort(np.concatenate(global_crossings))

        valid_peaks = []
        ref_samples = int(self.ref_ms * self.sr / 1000.0)
        last_peak = -ref_samples
        for p in all_crossings:
            if p > last_peak + ref_samples:
                valid_peaks.append(p)
                last_peak = p

        print(f"Extracting and aligning {len(valid_peaks)} spatial peaks...")
        expected_length = self.total_samples * self.n_channels

        concatenated_spikes = []
        indices_aligned = []
        rejected_artifacts = 0

        for p in valid_peaks:
            start = p - self.w_pre
            end = p + self.w_post

            if start < 0 or end >= len(self.xf_sort):
                continue

            window_matrix = self.xf_sort[start:end, :]
            spike_flattened = window_matrix.flatten(order='F')

            if len(spike_flattened) != expected_length:
                continue

            clipped = False
            for c in range(self.n_channels):
                if np.max(np.abs(window_matrix[:, c])) > (self.stdmax * self.sigma_n_array[c]):
                    clipped = True
                    break

            if not clipped:
                concatenated_spikes.append(spike_flattened)
                indices_aligned.append(p)
            else:
                rejected_artifacts += 1

        self.spikes = np.array(concatenated_spikes)
        self.spike_times = np.array(indices_aligned)

        print(f"[{'OK' if len(self.spikes) > 0 else 'WARNING'}] Extraction complete. {len(self.spikes)} spikes saved. ({rejected_artifacts} artifacts rejected)")
        return self.spikes

    # ==========================================
    # 4. WAVELET FEATURE EXTRACTION
    # ==========================================
    def extract_features(self):
        if len(self.spikes) == 0:
            print("[WARNING] No spikes available for feature extraction.")
            self.features = np.array([])
            return self.features

        print("Computing Wavelet Transform (Haar, 4 scales)...")
        features = []
        for spk in self.spikes:
            coeffs = pywt.wavedec(spk, 'haar', level=4)
            features.append(np.concatenate(coeffs))
        self.features = np.array(features)
        print(f"[OK] Features extracted: Matrix {self.features.shape}")
        return self.features

    # ==========================================
    # 5. DYNAMIC FEATURE SELECTION (LILLIEFORS + KNEE POINT)
    # ==========================================
    def select_features(self):
        if len(self.features) == 0:
            print("[WARNING] No features available for selection.")
            self.selected_features = np.array([])
            return

        print("Running Lilliefors Test and Knee-Point Selection...")
        ks_stats = []
        for i in range(self.features.shape[1]):
            col = self.features[:, i]
            mean, std = np.mean(col), np.std(col)
            if std == 0:
                 ks_stats.append(0)
                 continue

            clean_col = col[np.abs(col - mean) <= 3 * std]

            if len(clean_col) > 3:
                try:
                    stat, _ = lilliefors(clean_col)
                    ks_stats.append(stat)
                except ValueError:
                    ks_stats.append(0)
            else:
                ks_stats.append(0)

        ks_stats = np.array(ks_stats)
        sorted_indices = np.argsort(ks_stats)
        ks_sorted = ks_stats[sorted_indices]

        diffs = np.zeros(len(ks_sorted) - 10)
        for i in range(len(diffs)):
            diffs[i] = (ks_sorted[i+10] - ks_sorted[i]) / 10.0

        max_ks = np.max(ks_sorted) if np.max(ks_sorted) > 0 else 1
        diffs_norm = diffs / max_ks

        threshold_slope = 0.05 * np.max(diffs_norm) if np.max(diffs_norm) > 0 else 0
        knee_idx = 0
        for i in range(len(diffs_norm) - 2):
            if all(diffs_norm[i:i+3] > threshold_slope):
                knee_idx = i + 10
                break

        if knee_idx == 0 or knee_idx >= len(sorted_indices):
            knee_idx = len(sorted_indices) - 10
            if knee_idx < 0: knee_idx = 0

        self.selected_feat_indices = sorted_indices[knee_idx:]
        self.selected_features = self.features[:, self.selected_feat_indices]
        print(f"[OK] Selected {len(self.selected_feat_indices)} of {self.features.shape[1]} features for clustering.")

    # ==========================================
    # 6. AUTOMATED CLUSTERING
    # ==========================================
    def do_clustering(self):
        if len(self.spikes) == 0:
            print("[WARNING] Zero spikes available. Aborting clustering.")
            self.labels = np.array([])
            return

        if len(self.spikes) < 100:
             self.N_inc = max(5, int(len(self.spikes) * 0.1))
             print(f"[INFO] Few spikes detected ({len(self.spikes)}). Adjusting N_inc to {self.N_inc}")

        if len(self.spikes) < self.N_inc:
            print(f"[WARNING] Insufficient spikes for clustering. Marked as noise.")
            self.labels = np.zeros(len(self.spikes), dtype=int)
            return

        print("Simulating SPC partitions and applying automation rules...")
        try:
             Z = linkage(self.selected_features, method='ward', metric='euclidean')
        except Exception as e:
             print(f"[ERROR] Hierarchical linkage failed: {e}")
             self.labels = np.zeros(len(self.spikes), dtype=int)
             return

        distances = Z[:, 2]
        max_dist = np.max(distances)
        min_dist = np.min(distances)

        if max_dist == min_dist:
             print("[WARNING] Identical clustering distances. Aborting clustering.")
             self.labels = np.zeros(len(self.spikes), dtype=int)
             return

        thresholds = np.linspace(max_dist, min_dist, 50)
        tree_clusters = []

        for t_idx, thresh in enumerate(thresholds):
            labels = fcluster(Z, t=thresh, criterion='distance')
            unique_lbls, counts = np.unique(labels, return_counts=True)
            sorted_lbls = unique_lbls[np.argsort(-counts)]

            temp_clusters = []
            for lbl in sorted_lbls:
                idx_spikes = np.where(labels == lbl)[0]
                temp_clusters.append(set(idx_spikes))
            tree_clusters.append(temp_clusters)

        selected_clusters = []
        T_B = len(thresholds) - 1

        for t in range(1, len(thresholds)):
            if t > T_B: break
            clusters_curr = tree_clusters[t]
            clusters_prev = tree_clusters[t-1]
            if not clusters_curr or not clusters_prev: continue

            c1_curr_size = len(clusters_curr[0])
            c1_prev_size = len(clusters_prev[0])

            ratio = c1_curr_size / c1_prev_size if c1_prev_size > 0 else 1
            if ratio < self.thr_border:
                T_B = t
                break

            for c_curr in clusters_curr:
                if len(c_curr) >= self.N_inc:
                    selected_clusters.append((t, c_curr))

        final_clusters = []
        discarded = set()
        for i in range(len(selected_clusters)):
            if i in discarded: continue
            t_a, c_a = selected_clusters[i]
            for j in range(i + 1, len(selected_clusters)):
                t_b, c_b = selected_clusters[j]
                if len(c_a) == 0 or len(c_b) == 0: continue

                overlap = len(c_a.intersection(c_b)) / min(len(c_a), len(c_b))
                if overlap >= self.kO:
                    if t_a <= t_b: discarded.add(i)
                    else: discarded.add(j)

        for i in range(len(selected_clusters)):
            if i not in discarded:
                final_clusters.append(selected_clusters[i][1])

        self.labels = np.zeros(len(self.spikes), dtype=int)
        final_clusters.sort(key=len, reverse=True)

        cluster_id = 1
        for c_set in final_clusters:
            already_classified = sum(1 for idx in c_set if self.labels[idx] != 0)
            if already_classified / len(c_set) < 0.5:
                for idx in c_set:
                    if self.labels[idx] == 0:
                        self.labels[idx] = cluster_id
                cluster_id += 1

        n_clusters_found = cluster_id - 1
        print(f"[OK] Clustering complete. Isolated {n_clusters_found} neurons/clusters.")
    def plot_results(self, show_noise=True, max_spikes_plot=150):
        """
        Generate pages containing exactly six waveform subplots each (2 × 3).
        Display each spike only on the channel with the largest amplitude.
        """

        if not hasattr(self, 'labels') or len(self.labels) == 0:
            print("[ERROR] No processed labels found. Run clustering first.")
            return

        unique_labels = np.unique(self.labels)
        if not show_noise and 0 in unique_labels:
            unique_labels = unique_labels[unique_labels != 0]

        if len(unique_labels) == 0:
            print("[WARNING] No clusters available for plotting.")
            return

        # Create a single-channel time axis (about 2.13 ms at 30 kHz).
        samples_per_channel = self.total_samples
        x_ms = np.arange(samples_per_channel) * (1000.0 / self.sr)
        peak_ms = self.w_pre * (1000.0 / self.sr)

        colors = plt.cm.tab10(np.linspace(0, 1, max(10, len(unique_labels))))
        color_map = {lbl: col for lbl, col in zip(unique_labels, colors)}
        color_map[0] = 'gray'

        max_per_fig = 6
        chunks = [unique_labels[i:i + max_per_fig] for i in range(0, len(unique_labels), max_per_fig)]

        for fig_idx, chunk_labels in enumerate(chunks):
            cols = 3
            rows = 2
            fig = plt.figure(figsize=(15, 8))
            gs = fig.add_gridspec(rows, cols, hspace=0.35, wspace=0.25)

            for i, lbl in enumerate(chunk_labels):
                r = i // cols
                c = i % cols
                ax = fig.add_subplot(gs[r, c])

                idx_spikes = np.where(self.labels == lbl)[0]
                cluster_spikes = self.spikes[idx_spikes]

                title = "Noise/Unclassified" if lbl == 0 else f"Cluster {lbl}"
                cluster_color = color_map[lbl]

                if len(cluster_spikes) > 0:
                    spikes_3d = cluster_spikes.reshape(len(cluster_spikes), samples_per_channel, self.n_channels, order='F')

                    mean_all_channels = np.mean(spikes_3d, axis=0)

                    peak_to_peak = np.max(mean_all_channels, axis=0) - np.min(mean_all_channels, axis=0)
                    lead_channel = np.argmax(peak_to_peak)

                    lead_channel_spikes = spikes_3d[:, :, lead_channel]

                    n_plot = min(len(lead_channel_spikes), max_spikes_plot)
                    sub_idx = np.random.choice(len(lead_channel_spikes), n_plot, replace=False)
                    for spk_i in sub_idx:
                        ax.plot(x_ms, lead_channel_spikes[spk_i], color=cluster_color, alpha=0.08, lw=0.4)

                    mean_waveform = np.mean(lead_channel_spikes, axis=0)
                    std_waveform = np.std(lead_channel_spikes, axis=0)

                    ax.plot(x_ms, mean_waveform, color='black', lw=2.5,
                            label=f'Mean (n={len(cluster_spikes)})')
                    ax.fill_between(x_ms, mean_waveform - std_waveform, mean_waveform + std_waveform,
                                    color='black', alpha=0.12)

                    ax.text(0.95, 0.05, f'Physical Channel: {lead_channel+1}', transform=ax.transAxes,
                            fontsize=8, color='gray', ha='right', va='bottom', weight='semibold')

                ax.axvline(peak_ms, color='red', ls=':', lw=1.5, label='Peak')

                ax.set_title(title, fontsize=12, fontweight='bold')
                ax.set_xlabel("Time (ms)", fontsize=9)
                ax.set_ylabel("Amplitude (µV)", fontsize=9)
                ax.set_ylim([-180, 150])
                ax.grid(True, alpha=0.25, linestyle=':')
                ax.legend(loc='upper right', fontsize=8, frameon=True, facecolor='white', framealpha=0.8)

                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.tick_params(axis='both', labelsize=9)

            for j in range(len(chunk_labels), rows * cols):
                r = j // cols
                c = j % cols
                fig.add_subplot(gs[r, c]).axis('off')

            fig.canvas.manager.set_window_title(f"Waveforms - Page {fig_idx + 1}")
            fig.tight_layout()
            plt.show()
