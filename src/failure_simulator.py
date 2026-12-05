import numpy as np
import pandas as pd

SENSOR_GROUPS = {
    "vibration":   ["vib_rms", "vib_peak", "vib_kurtosis"],
    "acoustic":    ["acoustic_db", "acoustic_centroid_hz"],
    "temperature": ["temp_c"],
}

def inject_failure(df, sensor, mode, start, end, seed=0, severity=1.0):
    """
    Break one sensor group between rows [start, end).
    Returns (observed_df, failed_mask). The original df is never changed.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    failed = np.zeros(len(df), dtype=bool)

    for col in SENSOR_GROUPS[sensor]:
        vals = out[col].to_numpy(copy=True)
        std = df[col].std()

        if mode == "disconnect":
            vals[start:end] = np.nan
            failed[start:end] = True

        elif mode == "intermittent":
            i = start
            while i < end:
                if rng.random() < 0.01:                 # a dropout begins
                    burst = rng.integers(5, 40)         # lasts 5-40 seconds
                    vals[i:i + burst] = np.nan
                    failed[i:i + burst] = True
                    i += burst
                else:
                    i += 1

        elif mode == "degradation":
            ramp = np.linspace(0, 1, end - start)       # damage grows 0 -> 1
            drift = ramp * 2.0 * std * severity         # calibration drift
            noise = rng.normal(0, 1, end - start) * ramp * 0.5 * std * severity
            vals[start:end] = vals[start:end] + drift + noise
            failed[start:end] = True
        else:
            raise ValueError(f"unknown mode: {mode}")

        out[col] = vals

    return out, failed