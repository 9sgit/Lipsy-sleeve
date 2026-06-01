"""
Record windowed EMG + accelerometer data from an OpenBCI Cyton board for
offline model training.

All windows in a session receive the same label.  Run multiple sessions
to build up a balanced dataset.

Usage:
    # Record 2 minutes of non-seizure baseline:
    python collect.py --label 0 --duration 120

    # Record seizure data until Ctrl+C:
    python collect.py --label 1

    # Custom data directory and serial port:
    python collect.py --label 0 --data-dir ./my_dataset --port /dev/tty.usbserial-DM00CXN8

Output format (compatible with model.SeizureDataset):
    data/
        windows.npy   (N, 4, 1500) float32
        labels.npy    (N,)         int64
"""

import argparse
import os
import sys

import numpy as np

from pipeline import SeizureDetectionPipeline, PipelineConfig, WindowData
from cyton import OpenBCICyton

LABEL_NAMES = {0: "non-seizure", 1: "seizure"}


# ---------------------------------------------------------------------------
# Data I/O
# ---------------------------------------------------------------------------

def load_existing(data_dir):
    """Load existing .npy files from *data_dir* if present.

    Returns:
        (windows, labels) numpy arrays, or (None, None) for a fresh start.

    Raises:
        FileNotFoundError: if only one of the two files exists.
    """
    w_path = os.path.join(data_dir, "windows.npy")
    l_path = os.path.join(data_dir, "labels.npy")
    w_exists = os.path.isfile(w_path)
    l_exists = os.path.isfile(l_path)

    if w_exists and l_exists:
        windows = np.load(w_path)
        labels = np.load(l_path)
        if windows.shape[0] != labels.shape[0]:
            raise ValueError(
                f"Mismatched counts: {windows.shape[0]} windows vs "
                f"{labels.shape[0]} labels in {data_dir}"
            )
        return windows, labels

    if w_exists or l_exists:
        missing = l_path if w_exists else w_path
        raise FileNotFoundError(
            f"Corrupt dataset: {missing} is missing. "
            "Delete the other file or restore it to continue."
        )

    return None, None


def save_data(data_dir, windows, labels):
    """Save windows and labels arrays to *data_dir*."""
    os.makedirs(data_dir, exist_ok=True)
    np.save(os.path.join(data_dir, "windows.npy"), windows)
    np.save(os.path.join(data_dir, "labels.npy"), labels)


# ---------------------------------------------------------------------------
# Session collector
# ---------------------------------------------------------------------------

class SessionCollector:
    """Accumulates windows from the pipeline's on_result callback."""

    def __init__(self, label, existing_count):
        self.label = label
        self.existing_count = existing_count
        self._windows = []

    def on_result(self, window_data, _classification):
        """Pipeline callback — stack channels, cast, and store."""
        combined = np.concatenate(
            [window_data.emg, window_data.accel], axis=0
        ).astype(np.float32)
        self._windows.append(combined)

        n = len(self._windows)
        total = self.existing_count + n
        print(
            f"  [Session #{n} | Total #{total}]  "
            f"shape {combined.shape}  label={self.label} ({LABEL_NAMES[self.label]})"
        )

    def get_session_data(self):
        """Return (windows, labels) arrays for this session.

        Returns:
            (windows array shape (M, 4, 1500) float32,
             labels  array shape (M,) int64)
            or (None, None) if nothing was collected.
        """
        if not self._windows:
            return None, None
        windows = np.stack(self._windows, axis=0)
        labels = np.full(len(self._windows), self.label, dtype=np.int64)
        return windows, labels


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Record labelled EEG/EMG windows from an OpenBCI Cyton board."
    )
    p.add_argument(
        "--label", type=int, required=True, choices=[0, 1],
        help="Session label: 0=non-seizure, 1=seizure",
    )
    p.add_argument(
        "--data-dir", type=str, default="data",
        help="Directory for windows.npy and labels.npy (default: data)",
    )
    p.add_argument(
        "--duration", type=float, default=None,
        help="Recording duration in seconds (omit for indefinite, Ctrl+C to stop)",
    )
    p.add_argument(
        "--port", type=str, default='/dev/tty.usbserial-D200RB1R',
        help="Serial port (auto-detected if omitted)",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # Load any existing data
    existing_windows, existing_labels = load_existing(args.data_dir)
    existing_count = 0 if existing_windows is None else existing_windows.shape[0]

    # Print session banner
    duration_str = f"{args.duration:.0f}s" if args.duration else "indefinite (Ctrl+C to stop)"
    print("=" * 50)
    print("  Data Collection Session")
    print("=" * 50)
    print(f"  Label:     {args.label} ({LABEL_NAMES[args.label]})")
    print(f"  Data dir:  {args.data_dir}/")
    print(f"  Duration:  {duration_str}")
    print(f"  Existing:  {existing_count} windows")
    print("=" * 50)

    # Set up pipeline
    collector = SessionCollector(args.label, existing_count)
    config = PipelineConfig(emg_channels=[0], notch_freq=60.0)
    pipeline = SeizureDetectionPipeline(config=config, on_result=collector.on_result)

    # Connect to board
    print("\nInitializing OpenBCI Cyton Board...")
    board = OpenBCICyton(port=args.port)

    # Stream
    lapse = args.duration if args.duration else -1
    print("\nRecording... (first window appears after ~12s warmup)\n")
    try:
        board.start_streaming(pipeline.on_sample, lapse=lapse)
    except KeyboardInterrupt:
        pass
    finally:
        board.stop()
        board.disconnect()

    # Retrieve session data
    new_windows, new_labels = collector.get_session_data()

    if new_windows is None:
        print("\nNo windows collected. Data files unchanged.")
        sys.exit(0)

    # Merge with existing data
    if existing_windows is not None:
        all_windows = np.concatenate([existing_windows, new_windows], axis=0)
        all_labels = np.concatenate([existing_labels, new_labels], axis=0)
    else:
        all_windows = new_windows
        all_labels = new_labels

    # Save
    save_data(args.data_dir, all_windows, all_labels)

    # Summary
    counts = np.bincount(all_labels, minlength=2)
    print()
    print("=" * 50)
    print("  Session Complete")
    print("=" * 50)
    print(f"  Collected:     {len(new_labels)} new windows")
    print(f"  Total:         {len(all_labels)} windows "
          f"({existing_count} existing + {len(new_labels)} new)")
    print(f"  Non-seizure:   {counts[0]}")
    print(f"  Seizure:       {counts[1]}")
    print(f"  Saved to:      {args.data_dir}/")
    print("=" * 50)


if __name__ == "__main__":
    main()
