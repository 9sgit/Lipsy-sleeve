"""
Real-time signal processing pipeline for myoclonic seizure detection.

Ingests raw EMG and 3-axis accelerometer data streamed from an OpenBCI Cyton
board, filters and segments the signals into overlapping windows, and passes
each window to a placeholder ML classifier.

Usage:
    from cyton import OpenBCICyton
    from pipeline import SeizureDetectionPipeline, PipelineConfig

    config = PipelineConfig(emg_channels=[0], notch_freq=60.0)
    pipeline = SeizureDetectionPipeline(config=config, on_result=my_callback)

    board = OpenBCICyton()
    board.start_streaming(pipeline.on_sample)
"""

import numpy as np
from scipy.signal import iirnotch, butter, filtfilt
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Callable


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    """All tunable parameters for the processing pipeline.

    Attributes:
        sample_rate:    Board sampling rate in Hz.
        emg_channels:   0-indexed indices into OpenBCISample.channel_data to
                        treat as EMG signals. Defaults to channel 0 only.
        accel_axes:     0-indexed indices into OpenBCISample.aux_data for
                        accelerometer axes.  Defaults to [0, 1, 2] (X, Y, Z).
        notch_freq:     Mains frequency for the notch filter (50 or 60 Hz).
        notch_quality:  Quality factor (Q) for the notch filter.
        bandpass_low:   Lower cutoff for the bandpass filter in Hz.
        bandpass_high:  Upper cutoff for the bandpass filter in Hz.
        bandpass_order: Order of the Butterworth bandpass filter.
        window_duration: Window length in seconds.
        window_step:    Step (hop) size in seconds.  A step equal to half the
                        window duration gives 50 % overlap.
    """

    sample_rate: float = 250.0

    emg_channels: List[int] = field(default_factory=lambda: [0])
    accel_axes: List[int] = field(default_factory=lambda: [0, 1, 2])

    notch_freq: float = 60.0
    notch_quality: float = 30.0

    bandpass_low: float = 0.5
    bandpass_high: float = 10.0
    bandpass_order: int = 4

    window_duration: float = 6.0
    window_step: float = 3.0
    warmup_windows: int = 2  # discard this many initial windows (power-on transient)

    @property
    def window_samples(self) -> int:
        """Number of samples in one window."""
        return int(self.window_duration * self.sample_rate)

    @property
    def step_samples(self) -> int:
        """Number of new samples between consecutive windows."""
        return int(self.window_step * self.sample_rate)


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

class SignalFilter:
    """Applies a notch filter followed by a bandpass filter.

    Filter coefficients are computed once at construction time and reused
    for every call to ``apply``.  Filtering uses ``scipy.signal.filtfilt``
    for zero-phase distortion.
    """

    def __init__(self, config: PipelineConfig):
        self._config = config

        # Notch (band-stop) at mains frequency
        self._notch_b, self._notch_a = iirnotch(
            config.notch_freq, config.notch_quality, config.sample_rate
        )

        # Butterworth bandpass
        nyquist = config.sample_rate / 2.0
        low = config.bandpass_low / nyquist
        high = config.bandpass_high / nyquist
        self._bp_b, self._bp_a = butter(
            config.bandpass_order, [low, high], btype="band"
        )

    def apply(self, signal: np.ndarray) -> np.ndarray:
        """Filter a 1-D signal: notch then bandpass.

        Args:
            signal: 1-D numpy array of sample values for one channel.

        Returns:
            Filtered signal of the same length.
        """
        out = filtfilt(self._notch_b, self._notch_a, signal)
        out = filtfilt(self._bp_b, self._bp_a, out)
        return out


# ---------------------------------------------------------------------------
# Window Data Container
# ---------------------------------------------------------------------------

@dataclass
class WindowData:
    """Structured container for one processed window of synchronised data.

    Attributes:
        emg:                Filtered EMG array, shape (n_channels, window_samples).
        accel:              Filtered accelerometer array, shape (n_axes, window_samples).
        sample_rate:        Sampling rate used during capture (Hz).
        window_duration:    Length of this window in seconds.
        window_index:       Sequential counter (0-based) of emitted windows.
        start_sample_index: Global sample index at the start of this window.
    """

    emg: np.ndarray
    accel: np.ndarray
    sample_rate: float
    window_duration: float
    window_index: int
    start_sample_index: int


# ---------------------------------------------------------------------------
# ML Classifier Stub
# ---------------------------------------------------------------------------

def classify(window_data: WindowData) -> Optional[Dict[str, Any]]:
    """Classify a window as seizure or non-seizure using the CNN model.

    On first call, lazily loads ``SeizurePredictor`` from ``model.py``.
    If no trained weights file is found, returns ``None`` (same as the
    original stub behaviour) so the pipeline still runs during data
    collection before a model has been trained.

    Args:
        window_data: A WindowData instance for the current window.

    Returns:
        ``{"probability": float, "prediction": 0 or 1}`` when a trained
        model is available, otherwise ``None``.
    """
    predictor = _get_predictor()
    if predictor is None:
        return None
    return predictor.predict(window_data)


# Path to saved model weights — update after training.
_MODEL_WEIGHTS_PATH: str = "weights.pt"

_predictor_instance = None
_predictor_loaded = False


def _get_predictor():
    """Lazy-initialise the SeizurePredictor singleton.

    Returns the predictor if weights exist on disk, otherwise ``None``.
    Only attempts to import and load once; subsequent calls are free.
    """
    global _predictor_instance, _predictor_loaded
    if _predictor_loaded:
        return _predictor_instance

    _predictor_loaded = True
    import os
    if not os.path.isfile(_MODEL_WEIGHTS_PATH):
        return None

    try:
        from model import SeizurePredictor
        _predictor_instance = SeizurePredictor(weights_path=_MODEL_WEIGHTS_PATH)
    except Exception as e:
        import logging
        logging.warning("Could not load seizure model: %s", e)
    return _predictor_instance


# ---------------------------------------------------------------------------
# Streaming Buffer & Windowing
# ---------------------------------------------------------------------------

class StreamBuffer:
    """Accumulates incoming samples and manages overlapping window extraction.

    Internally uses fixed-length ``deque`` buffers (one per channel/axis).
    The deque automatically discards the oldest sample once full, so at any
    point the deque holds exactly the most recent ``window_samples`` values.
    A step counter triggers window extraction every ``step_samples`` new
    samples after the first full window has been collected.
    """

    def __init__(self, config: PipelineConfig):
        self._config = config
        n_emg = len(config.emg_channels)
        n_accel = len(config.accel_axes)

        self._emg_bufs: List[deque] = [
            deque(maxlen=config.window_samples) for _ in range(n_emg)
        ]
        self._accel_bufs: List[deque] = [
            deque(maxlen=config.window_samples) for _ in range(n_accel)
        ]

        self._total_samples = 0
        self._samples_since_window = 0
        self._window_index = 0
        self._primed = False  # True once first full window is collected
        self._warmup_remaining = config.warmup_windows

    def add_sample(self, channel_data: list, aux_data: list):
        """Append one sample to every tracked channel buffer.

        Args:
            channel_data: ``OpenBCISample.channel_data`` list.
            aux_data:     ``OpenBCISample.aux_data`` list.
        """
        for i, ch in enumerate(self._config.emg_channels):
            self._emg_bufs[i].append(channel_data[ch])

        for i, ax in enumerate(self._config.accel_axes):
            self._accel_bufs[i].append(aux_data[ax])

        self._total_samples += 1
        self._samples_since_window += 1

        # First full window collected — mark ready and trigger extraction
        if not self._primed and self._total_samples >= self._config.window_samples:
            self._primed = True
            self._samples_since_window = self._config.step_samples

        # Auto-discard warmup windows: reset the step counter so
        # window_ready() stays False.  get_window() is never called,
        # so _window_index remains 0 for the first real window.
        if (self._primed
                and self._warmup_remaining > 0
                and self._samples_since_window >= self._config.step_samples):
            self._warmup_remaining -= 1
            self._samples_since_window = 0

    def window_ready(self) -> bool:
        """Return True when a new complete window can be extracted."""
        return self._primed and self._samples_since_window >= self._config.step_samples

    def get_window(self) -> tuple:
        """Extract the current window from the buffers.

        Returns:
            ``(emg, accel, window_index, start_sample_index)`` where
            *emg* has shape ``(n_channels, window_samples)`` and *accel*
            has shape ``(n_axes, window_samples)``.
        """
        emg = np.array([list(buf) for buf in self._emg_bufs])
        accel = np.array([list(buf) for buf in self._accel_bufs])

        start_idx = self._total_samples - self._config.window_samples
        win_idx = self._window_index

        self._window_index += 1
        self._samples_since_window = 0

        return emg, accel, win_idx, start_idx


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class SeizureDetectionPipeline:
    """End-to-end streaming pipeline: buffer -> filter -> window -> classify.

    Pass ``on_sample`` as the callback to
    ``OpenBCICyton.start_streaming()`` to run the full pipeline in
    real time.

    Args:
        config:    A ``PipelineConfig`` instance (uses defaults if omitted).
        on_result: Optional callback invoked as
                   ``on_result(window_data, classification)`` after each
                   window is processed.  Useful for logging, UI updates,
                   or downstream alerting.
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        on_result: Optional[Callable[[WindowData, Any], None]] = None,
    ):
        self.config = config or PipelineConfig()
        self._buffer = StreamBuffer(self.config)
        self._filter = SignalFilter(self.config)
        self._on_result = on_result

    def on_sample(self, sample):
        """Callback for ``OpenBCICyton.start_streaming()``.

        Buffers the incoming sample.  When a full window is available it is
        filtered, packaged into a ``WindowData`` object, and forwarded to
        the classifier stub.

        Args:
            sample: An ``OpenBCISample`` instance from the Cyton driver.
        """
        self._buffer.add_sample(sample.channel_data, sample.aux_data)

        if self._buffer.window_ready():
            self._process_window()

    def _process_window(self):
        """Extract, filter, package, and classify one window."""
        raw_emg, raw_accel, win_idx, start_idx = self._buffer.get_window()

        filtered_emg = np.array(
            [self._filter.apply(ch) for ch in raw_emg]
        )
        filtered_accel = np.array(
            [self._filter.apply(ax) for ax in raw_accel]
        )

        window = WindowData(
            emg=filtered_emg,
            accel=filtered_accel,
            sample_rate=self.config.sample_rate,
            window_duration=self.config.window_duration,
            window_index=win_idx,
            start_sample_index=start_idx,
        )

        result = classify(window)

        if self._on_result is not None:
            self._on_result(window, result)


# ---------------------------------------------------------------------------
# Standalone demo (requires a connected Cyton board)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import time as _time

    # Load .env file automatically so the user doesn't need to `source .env`
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=str, default=None)
    parser.add_argument(
        "--disable-alerts", action="store_true",
        help="Disable the Twilio emergency alert system",
    )
    args = parser.parse_args()

    from cyton import OpenBCICyton

    def log_result(window: WindowData, prediction):
        emg_range = window.emg.max() - window.emg.min()
        print(
            f"Window {window.window_index:>3d} | "
            f"start {window.start_sample_index:>6d} | "
            f"EMG {window.emg.shape} range {emg_range:.2f} | "
            f"Accel {window.accel.shape} | "
            f"prediction: {prediction}"
        )

    # --- Alert system integration ---
    # The alert module monitors predictions from the classifier and
    # triggers a Twilio emergency call when 4 of the last 5 windows
    # are classified as seizure.
    callbacks = [log_result]
    if not args.disable_alerts:
        try:
            from alert import create_alert_callback
            alert_cb = create_alert_callback()
            callbacks.append(alert_cb)
            print("Emergency alert system: ENABLED")
        except ImportError:
            print("Warning: alert module not available, alerts disabled.")
    else:
        print("Emergency alert system: DISABLED (--disable-alerts)")

    def combined_callback(window: WindowData, prediction):
        """Fan-out to all registered callbacks."""
        for cb in callbacks:
            try:
                cb(window, prediction)
            except Exception as exc:
                import logging
                logging.error("Callback error: %s", exc)
    # --- End alert system integration ---

    config = PipelineConfig(
        emg_channels=[0],      # single-channel EMG on channel 1
        notch_freq=60.0,       # North-American mains
    )

    pipeline = SeizureDetectionPipeline(config=config, on_result=combined_callback)

    print("Initializing OpenBCI Cyton Board...")
    try:
        board = OpenBCICyton(port=args.port)
    except OSError as exc:
        print(f"\nCould not connect to Cyton board: {exc}")
        if not args.disable_alerts:
            print(
                "Dashboard is still running at http://localhost:"
                f"{__import__('os').environ.get('ALERT_WEBHOOK_PORT', '5001')}"
            )
            print("Waiting for board connection... (Ctrl+C to stop)")
            try:
                while True:
                    _time.sleep(1)
            except KeyboardInterrupt:
                print("\nStopped.")
        raise SystemExit(1)

    print("\nStarting seizure-detection pipeline... (Ctrl+C to stop)")
    try:
        board.start_streaming(pipeline.on_sample)
    except KeyboardInterrupt:
        print("\nStopping...")
        board.stop()
        board.disconnect()
        print("Done.")
