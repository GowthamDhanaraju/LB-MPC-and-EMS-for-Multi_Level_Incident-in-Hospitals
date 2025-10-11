# hospital_mpc/forecasting.py

import numpy as np
from . import config

def get_ann_forecasts():
    """
    Placeholder for an ANN-based forecasting model.
    For now, it returns forecasts from a mathematical model.
    """
    # In a real implementation, you would load a trained ANN model
    # and use it to predict the future values.
    # e.g., model = tf.keras.models.load_model('forecast_model.h5')
    # e.g., forecasts = model.predict(input_data)
    return get_mathematical_forecasts()

def get_mathematical_forecasts():
    """Generates 24-hour forecasts for weather and uncontrollable loads."""
    steps = config.SUPERVISORY_STEPS
    minutes = np.arange(steps) * config.SUPERVISORY_TIMESTEP_MIN
    hours = minutes / 60.0

    # Outdoor Temperature (°C) - Sinusoidal daily pattern
    t_out_forecast = 15 + 10 * np.sin((hours - 8) * np.pi / 12)

    # PV Generation (kW) - Bell-shaped curve
    pv_forecast = np.maximum(0, 75 * np.sin((hours - 6) * np.pi / 12) * (1 - (hours - 13)**2 / 100))

    # Uncontrollable Loads (kW) - e.g., medical equipment, lighting
    base_load = 50
    peak_load = 100
    uncontrollable_load_forecast = base_load + (peak_load - base_load) * (
        0.5 * (1 + np.sin((hours - 9) * np.pi / 12))
    )

    # Internal heat gains from people and equipment (kW)
    internal_gain_kw = np.full(steps, 15.0)

    return {
        't_out_c': t_out_forecast,
        'pv_kw': pv_forecast,
        'uncontrollable_load_kw': uncontrollable_load_forecast,
        'internal_gain_kw': internal_gain_kw
    }

def get_real_time_measurements(forecasts, supervisory_step, realtime_step):
    """
    Simulates real-time measurements by adding noise to forecasts.
    Interpolates 15-min forecasts to 1-min resolution.
    """
    # Interpolate supervisory forecasts to the current minute
    interp_factor = realtime_step / config.REALTIME_STEPS_PER_SUPERVISORY_STEP
    
    def interpolate(data, step):
        if step + 1 < len(data):
            return data[step] * (1 - interp_factor) + data[step+1] * interp_factor
        return data[step]

    pv_forecast_interp = interpolate(forecasts['pv_kw'], supervisory_step)
    load_forecast_interp = interpolate(forecasts['uncontrollable_load_kw'], supervisory_step)
    
    # Add random noise to simulate forecast error
    pv_real = pv_forecast_interp * (1 + (np.random.rand() - 0.5) * 0.2) # +/- 10% error
    load_real = load_forecast_interp * (1 + (np.random.rand() - 0.5) * 0.1) # +/- 5% error
    
    # Add high-frequency noise for supercapacitor to handle
    load_real += 15 * np.sin(realtime_step * np.pi) # Simulates MRI-like spikes
    
    return {'pv_kw': pv_real, 'uncontrollable_load_kw': load_real}
