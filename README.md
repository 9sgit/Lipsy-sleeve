# Lipsy — Real-Time Seizure Detection System

A real-time myoclonic seizure detection system built on the OpenBCI Cyton board. Streams EMG and accelerometer data through a signal processing pipeline, classifies 6-second windows with a 1D CNN, and triggers automated Twilio emergency calls with GPS location when repeated seizures are detected. Includes a live web dashboard for monitoring.

## Architecture

```
OpenBCI Cyton Board (250 Hz, 8 EEG + 3-axis accel)
        │
        ▼
   cyton.py ──── Serial driver, packet parsing, auto-port detection
        │
        ▼
  pipeline.py ── 60 Hz notch filter → 0.5–10 Hz bandpass → 6s overlapping windows
        │
        ▼
   model.py ──── SeizureCNN (1D CNN, 94K params) → P(seizure)
        │
        ▼
   alert.py ──── 4-of-5 rolling trigger → Twilio call + GPS location
        │                                  + Flask dashboard + WebSocket
        ▼
  dashboard.html ── Live probability chart, map, event log, analytics
```

## Model

| | |
|---|---|
| **Architecture** | 4-layer 1D CNN (Conv→BN→ReLU→MaxPool) + FC head |
| **Input** | (4, 1500) — 1 EMG + 3 accel channels, 6 seconds at 250 Hz |
| **Parameters** | 94,241 |
| **Conv channels** | 32 → 64 → 128 → 128 (kernels: 7, 5, 3, 3) |
| **Head** | GAP → Linear(128→64) → ReLU → Dropout(0.3) → Linear(64→1) → Sigmoid |
| **Loss / Optimizer** | BCE / Adam (lr=1e-3, weight_decay=1e-4) |
| **Dataset** | 832 windows (536 non-seizure, 296 seizure) |
| **Accuracy** | 98.9% — Precision 98.0%, Recall 99.0%, F1 98.5% |

## Quick Start

### Prerequisites

- Python 3.8+
- OpenBCI Cyton board (optional — dashboard runs without it)

### Install dependencies

```bash
pip install numpy scipy torch pyserial flask flask-sock twilio python-dotenv certifi
```

### Configure Twilio (optional, for emergency calls)

Create a `.env` file:

```bash
TWILIO_ACCOUNT_SID="your_sid"
TWILIO_AUTH_TOKEN="your_token"
TWILIO_FROM_NUMBER="+1xxxxxxxxxx"
EMERGENCY_CONTACT_NUMBER="+1xxxxxxxxxx"
TWILIO_WEBHOOK_BASE_URL="https://your-ngrok-url.ngrok-free.dev"
ALERT_WEBHOOK_PORT=5001
```

For the webhook URL, run `ngrok http 5001` in a separate terminal and paste the HTTPS URL.

### Run

```bash
python pipeline.py
```

The dashboard is available at **http://localhost:5001** (append `?dev` to skip sign-in).

If the Cyton board is not connected, the dashboard still runs — you'll see:

```
Could not connect to Cyton board: Cannot find OpenBCI port
Dashboard is still running at http://localhost:5001
```

### Options

```
python pipeline.py --port /dev/tty.usbserial-XXXX   # specify serial port
python pipeline.py --disable-alerts                   # no Twilio/dashboard
```

## Data Collection

Record labeled sessions for training:

```bash
python collect.py --label 0                     # record non-seizure baseline
python collect.py --label 1                     # record seizure activity
python collect.py --label 0 --duration 120      # 2-minute session
```

Data is saved to `data/windows.npy` (N, 4, 1500) and `data/labels.npy` (N,). New sessions are appended to existing data.

## Alert System

When 4 of the last 5 inference windows are classified as seizure:

1. An automated Twilio voice call is placed to the emergency contact
2. The call announces the seizure detection and the patient's current GPS location
3. The caretaker is prompted to confirm verbally ("yes", "I understand", "on my way")
4. A 10-minute cooldown prevents repeated calls
5. The event is logged with location data and displayed on the dashboard

Location is determined via IP geolocation (ip-api.com with ipinfo.io fallback) and reverse geocoded to a street address using OpenStreetMap Nominatim.

## Dashboard

The Lipsy dashboard provides:

- **Real-time probability chart** — live seizure probability over time via WebSocket
- **System state** — normal / suspected / triggered / cooldown
- **Device location map** — Leaflet + OpenStreetMap showing the device's position
- **Event log** — timestamped seizure events with peak probability and location
- **Signal features** — RMS, variance, peak-to-peak, gyro RMS
- **Analytics** — session trends, risk distribution, state timeline
- **Medication log** — track medications with timestamps
- **AI chat** — ask questions about system status (supports Dedalus Labs API)
- **System controls** — start/stop/reset/simulate/calibrate

## Project Structure

```
├── pipeline.py      Signal processing pipeline + main entry point
├── model.py         SeizureCNN model, dataset, trainer, predictor
├── alert.py         Twilio calls, Flask dashboard server, GPS location
├── cyton.py         OpenBCI Cyton serial driver
├── collect.py       Data collection CLI for recording training sessions
├── dashboard.html   Web UI (single-page app)
├── weights.pt       Trained model checkpoint
├── data/
│   ├── windows.npy  Training data (832, 4, 1500)
│   └── labels.npy   Labels (832,) binary
└── .env             Twilio credentials (not committed)
```

## Signal Processing

| Stage | Details |
|---|---|
| Sampling | 250 Hz, 8 EEG channels + 3-axis accelerometer |
| Notch filter | 60 Hz (Q=30) — rejects mains hum |
| Bandpass filter | 0.5–10 Hz, 4th-order Butterworth |
| Windowing | 6-second windows, 50% overlap (3s step) |
| Warmup | First 2 windows discarded (filter transients) |
| Channels used | 1 EMG (ch0) + 3 accelerometer axes = 4 input channels |
