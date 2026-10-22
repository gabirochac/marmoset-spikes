"""Interactive cluster curation widget (Jupyter)."""
import base64
import io

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, display
from matplotlib.figure import Figure

_CLUSTER_CARD_CSS = """
<style>
.wc-cluster-card {
    position: relative;
    border-radius: 6px;
    transition: box-shadow 0.15s ease, border-color 0.15s ease;
}
.wc-cluster-card .jupyter-widgets-output-area,
.wc-cluster-card .jupyter-widgets-output-area .output_scroll,
.wc-cluster-card .jp-OutputArea-output {
    overflow: visible !important;
    max-height: none !important;
    height: auto !important;
}
.wc-cluster-card.wc-selected {
    border-color: #2e7d32 !important;
    box-shadow: 0 0 0 3px rgba(46, 125, 50, 0.55);
}
.wc-cluster-card.wc-selected::after {
    content: "";
    position: absolute;
    inset: 0;
    background: rgba(46, 125, 50, 0.15);
    border-radius: 4px;
    pointer-events: none;
}
</style>
"""


class ClusterSelector:
    """
    Interactive visual curation: shows each cluster's mean waveform (on its
    lead channel, same convention as WaveClusPipeline.plot_results) next to a
    checkbox, so valid clusters can be picked without typing/matching IDs by
    hand. Check the clusters you want to keep, then click "Confirm selection".
    """
    def __init__(self, pipe, show_noise=False, max_spikes_plot=150, n_cols=4):
        self.pipe = pipe
        self.checkboxes = {}
        self.selected_labels = []

        # Close every ipywidgets widget still alive in this kernel (cards,
        # Output areas, checkboxes, progress bar...) before building a new
        # set. Widgets are never garbage-collected just because the cell was
        # re-run: the previous ClusterSelector's tree stays registered and
        # visible, which is why re-running this cell kept stacking one more
        # copy of every card's image on top of the old ones.
        widgets.Widget.close_all()
        plt.close('all')

        unique_labels = np.unique(pipe.labels)
        if not show_noise:
            unique_labels = unique_labels[unique_labels != 0]

        samples_per_channel = pipe.total_samples
        x_ms = np.arange(samples_per_channel) * (1000.0 / pipe.sr)
        peak_ms = pipe.w_pre * (1000.0 / pipe.sr)

        display(HTML(_CLUSTER_CARD_CSS))

        # Build empty cards first and display them immediately, so progress is
        # visible right away instead of the cell looking stuck while dozens of
        # figures render before anything is shown.
        cards = []
        pending = []
        for lbl in unique_labels:
            out = widgets.HTML(value='<i>rendering...</i>')
            checkbox = widgets.Checkbox(value=False, description="Select", indent=False)
            self.checkboxes[int(lbl)] = checkbox

            card = widgets.VBox(
                [out, checkbox],
                layout=widgets.Layout(border='1px solid #ddd', padding='4px', margin='2px'),
            )
            card.add_class('wc-cluster-card')
            checkbox.observe(self._make_toggle_handler(card), names='value')
            cards.append(card)
            pending.append((lbl, out))

        self.progress = widgets.IntProgress(
            min=0, max=max(len(pending), 1), value=0,
            description="Generating:", layout=widgets.Layout(width='300px'),
        )
        self.status = widgets.Output()
        self.confirm_button = widgets.Button(description="Confirm selection", button_style='success')
        self.confirm_button.on_click(self._on_confirm)

        grid = widgets.GridBox(cards, layout=widgets.Layout(grid_template_columns=f"repeat({n_cols}, 1fr)"))
        display(widgets.VBox([self.progress, grid, self.confirm_button, self.status]))

        # Render each cluster's plot into its already-visible placeholder,
        # updating the progress bar as we go.
        for lbl, out in pending:
            idx_spikes = np.where(pipe.labels == lbl)[0]
            cluster_spikes = pipe.spikes[idx_spikes]
            n_spikes = len(cluster_spikes)

            spikes_3d = cluster_spikes.reshape(n_spikes, samples_per_channel, pipe.n_channels, order='F')
            mean_all_channels = np.mean(spikes_3d, axis=0)
            peak_to_peak = np.max(mean_all_channels, axis=0) - np.min(mean_all_channels, axis=0)
            lead_channel = np.argmax(peak_to_peak)
            lead_channel_spikes = spikes_3d[:, :, lead_channel]

            mean_waveform = np.mean(lead_channel_spikes, axis=0)
            std_waveform = np.std(lead_channel_spikes, axis=0)

            # Render with a standalone Figure (no pyplot) into a PNG and
            # assign it to the card's HTML widget as an inline <img>. Setting .value replaces
            # the picture, so a card can never accumulate several copies the
            # way an Output widget fed by display()/inline-backend hooks can.
            fig = Figure(figsize=(3.0, 2.2))
            ax = fig.subplots()
            n_plot = min(n_spikes, max_spikes_plot)
            sub_idx = np.random.choice(n_spikes, n_plot, replace=False)
            for spk_i in sub_idx:
                ax.plot(x_ms, lead_channel_spikes[spk_i], color='steelblue', alpha=0.08, lw=0.4)
            ax.plot(x_ms, mean_waveform, color='black', lw=2)
            ax.fill_between(x_ms, mean_waveform - std_waveform, mean_waveform + std_waveform,
                             color='black', alpha=0.12)
            ax.axvline(peak_ms, color='red', ls=':', lw=1)
            ax.set_title(f"Cluster {lbl} (n={n_spikes}, ch{lead_channel + 1})", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=100)
            png_b64 = base64.b64encode(buf.getvalue()).decode('ascii')
            out.value = f'<img src="data:image/png;base64,{png_b64}" style="width:100%;height:auto;display:block;">'

            self.progress.value += 1

        self.progress.description = "Done:"

    def _make_toggle_handler(self, card):
        def _handler(change):
            if change['new']:
                card.add_class('wc-selected')
            else:
                card.remove_class('wc-selected')
        return _handler

    def _on_confirm(self, _):
        self.selected_labels = sorted(lbl for lbl, cb in self.checkboxes.items() if cb.value)
        self.status.clear_output()
        with self.status:
            print(f"[OK] {len(self.selected_labels)} clusters selected: {self.selected_labels}")

    def get_selected(self):
        return self.selected_labels
