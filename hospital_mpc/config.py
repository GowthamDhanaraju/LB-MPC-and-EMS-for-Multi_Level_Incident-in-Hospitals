# hospital_mpc/config.py

import numpy as np

# --- Simulation Parameters ---
SIMULATION_HOURS = 24
SUPERVISORY_TIMESTEP_MIN = 60 # Supervisory MPC runs on a 1-hour interval for simplicity
TOTAL_STEPS = SIMULATION_HOURS * (60 // SUPERVISORY_TIMESTEP_MIN)

# --- Thermal Model Parameters (RC Model) ---
C_MASS_KWH_PER_C = 15.0   # Thermal mass of the zone (kWh/°C) - INCREASED VALUE
R_WALL_C_PER_KW = 2.0     # Thermal resistance of walls (°C/kW)
T_ZONE_MIN_C = 22.0       # Minimum required indoor temperature (°C)
T_ZONE_MAX_C = 25.0       # Maximum required indoor temperature (°C)
HVAC_COP = 3.0            # Coefficient of Performance for the HVAC system

# --- Electrical Asset Parameters ---
# BESS Parameters
BESS_CAPACITY_KWH = 200.0
BESS_MAX_POWER_KW = 50.0
BESS_INITIAL_SOC = 0.5
BESS_EFFICIENCY = 0.95

# DG Parameters
DG_MAX_POWER_KW = 100.0

# --- Cost Parameters ---
# Time-of-Use (ToU) grid pricing ($/kWh)
GRID_PRICE_TOU = np.array([
    0.10, 0.10, 0.10, 0.10, 0.10, 0.10, # Off-peak
    0.15, 0.15, 0.20, 0.20, 0.20, 0.25, # Mid-peak to Peak
    0.25, 0.25, 0.20, 0.20, 0.15, 0.15, # Peak to Mid-peak
    0.10, 0.10, 0.10, 0.10, 0.10, 0.10  # Off-peak
])

# DG quadratic fuel cost: C(P) = a*P^2 + b*P + c ($/hr)
DG_COST_A = 0.001
DG_COST_B = 0.2
DG_COST_C = 5 # Cost to turn on

# Battery degradation cost ($/kWh cycled)
BATT_DEG_COST_PER_KWH = 0.05

# Penalty for violating thermal comfort bands ($ per °C)
THERMAL_PENALTY_WEIGHT = 1000.0