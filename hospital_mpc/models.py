# hospital_mpc/models.py

from . import config
import numpy as np

class ThermalZoneModel:
    """Implements the RC thermal model for a hospital zone."""
    def __init__(self, initial_temp_c):
        self.t_in = initial_temp_c
        self.C = config.C_MASS_KWH_PER_C
        self.R = config.R_WALL_C_PER_KW

    def step(self, t_out_c, q_solar_kw, q_internal_kw, q_hvac_kw):
        """
        Updates the indoor temperature based on the state-space equation[cite: 40].
        This is a discrete-time approximation of the differential equation.
        """
        dt_hours = config.SUPERVISORY_TIMESTEP_MIN / 60.0
        
        # Equation: C * dT_in/dt = (T_out - T_in)/R + Q_solar + Q_internal + Q_hvac
        dT_in = (
            (t_out_c - self.t_in) / self.R +
            q_solar_kw +
            q_internal_kw +
            q_hvac_kw
        ) * (dt_hours / self.C)
        
        self.t_in += dT_in
        return self.t_in

class BESSModel:
    """Models the Battery Energy Storage System."""
    def __init__(self):
        self.soc = config.BESS_INITIAL_SOC
        self.capacity_kwh = config.BESS_CAPACITY_KWH
        self.max_power_kw = config.BESS_MAX_POWER_KW
        self.efficiency = config.BESS_EFFICIENCY

    def step(self, power_kw):
        """Updates the state of charge based on power flow."""
        dt_hours = config.SUPERVISORY_TIMESTEP_MIN / 60.0
        
        # Apply efficiency losses
        if power_kw > 0: # Discharging
            energy_change_kwh = power_kw * dt_hours / self.efficiency
        else: # Charging
            energy_change_kwh = power_kw * dt_hours * self.efficiency
            
        # Update SoC and apply limits [cite: 84]
        self.soc -= energy_change_kwh / self.capacity_kwh
        self.soc = np.clip(self.soc, 0, 1)
        
        return self.soc