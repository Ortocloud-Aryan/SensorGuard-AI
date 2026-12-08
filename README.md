
# SensorGuard AI

## 🚀 Live Demo

Try SensorGuard AI here:

https://sensorguard-ai-ajqpvvhxhu7txjrwnoasbr.streamlit.app/

demo video github repo : https://github.com/Ortocloud-Aryan/SensorGuard-AI_demo_video/tree/main

### An Adaptive Multimodal Sensor Intelligence System

SensorGuard AI is an AI-powered prototype designed to maintain sensor intelligence when one or more sensor modalities become unavailable.

It demonstrates how machine learning can reconstruct missing sensor features using information from other available sensors, helping reduce the impact of sensor failures in industrial monitoring systems.

## The Problem

Industrial monitoring systems depend on multiple sensors to track equipment health. When a sensor disconnects or provides intermittent readings, important information may become unavailable.

Traditional monitoring systems can struggle when one modality fails.

## Our Solution

SensorGuard AI uses a multimodal machine learning approach to:

- Monitor vibration, acoustic, and temperature signals.
- Simulate sensor disconnection and intermittent failures.
- Reconstruct missing sensor features using the remaining modalities.
- Estimate prediction uncertainty.
- Compare reconstructed values against actual measurements when a sensor recovers.

## Industrial Use Case

The prototype focuses on industrial motor condition monitoring.

| Sensor | Features |
|---|---|
| Vibration | RMS, peak, kurtosis |
| Acoustic | Sound level, spectral centroid |
| Temperature | Temperature in °C |

## System Architecture

1. Generate or load multimodal sensor data.
2. Extract temporal and statistical features.
3. Simulate sensor failures.
4. Use trained Random Forest regression models to reconstruct missing features.
5. Estimate uncertainty around predictions.
6. Visualize sensor health, reconstruction, and recovery in a Streamlit dashboard.

## Technology Stack

- Python
- NumPy
- Pandas
- Scikit-learn
- Random Forest Regression
- Plotly
- Streamlit
- Joblib
- Jupyter Notebook

## Project Structure

```text
SensorGuard_AI/
├── dashboard/
│   └── app.py
├── data/
│   └── healthy_features.csv
├── models/
│   ├── recon_acoustic.joblib
│   ├── recon_temperature.joblib
│   └── recon_vibration.joblib
├── Notebook/
│   └── 01_sensor_simulation.ipynb
├── src/
│   ├── failure_simulator.py
│   └── reconstruction.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Ortocloud-Aryan/SensorGuard-AI.git
cd SensorGuard-AI
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the dashboard

```bash
streamlit run dashboard/app.py
```

## Evaluation

The prototype evaluates reconstruction on a held-out test period using metrics such as:

- Mean Absolute Error (MAE)
- Baseline error comparison
- Prediction interval coverage

Actual performance depends on the sensor modality and simulated failure scenario.

## Current Scope and Limitations

- The current prototype uses simulated industrial motor sensor data.
- Reconstruction focuses on sensor feature values, not raw audio or vibration waveforms.
- The dashboard demonstrates one sensor failure at a time.
- The prototype does not yet establish performance on real industrial hardware or production environments.
- Automatic model recalibration is a potential future enhancement.

## Future Improvements

- Integration with real IoT sensors and ESP32 devices.
- Validation using real industrial datasets.
- Improved uncertainty estimation.
- Support for multiple simultaneous sensor failures.
- Edge deployment for real-time industrial monitoring.

## Author

**Aryan Soni**

GitHub: [Ortocloud-Aryan](https://github.com/Ortocloud-Aryan)

---

*SensorGuard AI — Keeping industrial intelligence alive, even when sensors go silent.*
