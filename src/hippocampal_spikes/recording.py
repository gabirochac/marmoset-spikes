"""Loading Open Ephys recordings and extracting the analysis segment."""
import gc

import numpy as np


def load_recording(path):
    """Open an Open Ephys session folder and return its first recording."""
    from open_ephys.analysis import Session  # imported lazily: only needed to read raw data

    session = Session(path)
    return session.recordnodes[0].recordings[0]


def get_stimulus_times(recording):
    """
    Stimulus onset/offset times (s), aligned to the sync TTL line.

    Line 1 carries the stimulus (alternating ON/OFF edges) and line 2 the
    reference used as time zero.
    """
    events = recording.events
    stim = events.loc[events['line'] == 1, 'timestamp'].values - events.loc[events['line'] == 2, 'timestamp'][0]
    return stim[0::2], stim[1::2]


def extract_segment(recording, channels, start, end, srate):
    """
    Load the [start, end] segment (s) of the selected channels.

    Returns (data, time): the (samples, channels) matrix and an absolute-time
    vector (s) aligned with its rows. The full matrix is released after slicing.
    """
    start_idx = int(np.floor(start * srate))
    end_idx = int(np.ceil(end * srate))

    raw_data = recording.continuous[0].get_samples(
        start_sample_index=start_idx,
        end_sample_index=end_idx,
    )
    data = raw_data[:, channels].copy()
    del raw_data
    gc.collect()

    time = (np.arange(data.shape[0]) / srate) + start

    print(f"Signal matrix: {data.shape[0]} samples x {data.shape[1]} channels selected")
    print(f"Time window:  From {start:.2f}s to {end:.2f}s")
    print(f"Total Duration:    {time[-1] - time[0]:.2f} seconds")
    print("-" * 50)
    return data, time
