# hospital_mpc/forecasting.py

import numpy as np
from . import config

def get_forecasts():
    """Generates 24-hour forecasts for weather and uncontrollable loads."""
    steps = config.TOTAL_STEPS
    hours = np.arange(steps)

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
    internal_gain_kw = np.full(steps, 15.0) # Assume a constant 15 kW internal gain

    return {
        't_out_c': t_out_forecast,
        'pv_kw': pv_forecast,
        'uncontrollable_load_kw': uncontrollable_load_forecast,
        'internal_gain_kw': internal_gain_kw
    }

def get_real_time_measurements(forecasts, step):
    """Simulates real-time measurements by adding noise to forecasts."""
    pv_real = forecasts['pv_kw'][step] * (1 + (np.random.rand() - 0.5) * 0.2) # +/- 10% error
    load_real = forecasts['uncontrollable_load_kw'][step] * (1 + (np.random.rand() - 0.5) * 0.1) # +/- 5% error
    return {'pv_kw': pv_real, 'uncontrollable_load_kw': load_real}