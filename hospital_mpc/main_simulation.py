# hospital_mpc/main_simulation.py

import matplotlib.pyplot as plt
import numpy as np

from . import config
from .forecasting import get_forecasts, get_real_time_measurements
from .models import ThermalZoneModel, BESSModel
from .mpc_controller import SupervisoryMPC

def run_simulation():
    """Main function to run the electro-thermal MPC simulation."""
    
    # 1. Get 24-hour Forecasts
    forecasts = get_forecasts()
    
    # 2. Run Supervisory MPC to get the optimal 24-hour plan
    mpc = SupervisoryMPC(forecasts)
    optimal_plan = mpc.create_optimal_plan()
    
    if optimal_plan is None:
        return

    # Unpack the optimal plan
    p_grid_plan, p_dg_plan, p_bess_plan, q_hvac_plan = optimal_plan.T
    p_hvac_plan = q_hvac_plan / config.HVAC_COP
    
    # 3. Simulate the day, applying the plan and correcting for errors in real-time
    print("\n⚡️ Starting real-time simulation loop...")
    
    # Initialize models
    thermal_zone = ThermalZoneModel(initial_temp_c=23.5)
    bess = BESSModel()

    # History for plotting
    history = {
        't_in_c': [], 'bess_soc': [], 'p_grid_kw': [], 'p_dg_kw': [],
        'p_bess_kw': [], 'p_pv_kw': [], 'p_load_kw': [], 'cost': []
    }

    cumulative_cost = 0
    for k in range(config.TOTAL_STEPS):
        # Get "real" measurements for the current step (forecast + noise)
        real_measurements = get_real_time_measurements(forecasts, k)
        
        # --- Level 2: Real-Time Control Logic ---
        planned_net_load = forecasts['uncontrollable_load_kw'][k] + p_hvac_plan[k] - forecasts['pv_kw'][k]
        real_net_load = real_measurements['uncontrollable_load_kw'] + p_hvac_plan[k] - real_measurements['pv_kw']
        
        power_error_kw = real_net_load - planned_net_load
        
        p_bess_actual = p_bess_plan[k] + power_error_kw
        p_bess_actual = np.clip(p_bess_actual, -config.BESS_MAX_POWER_KW, config.BESS_MAX_POWER_KW)
        
        p_grid_actual = p_grid_plan[k] + (power_error_kw - (p_bess_actual - p_bess_plan[k]))
        p_dg_actual = p_dg_plan[k]
        
        # --- Update System State ---
        internal_gain = forecasts['internal_gain_kw'][k]
        t_in = thermal_zone.step(forecasts['t_out_c'][k], 0, internal_gain, q_hvac_plan[k])
        soc = bess.step(p_bess_actual)
        
        # Calculate cost for this step
        step_cost = (p_grid_actual * config.GRID_PRICE_TOU[k]) + \
                    (config.DG_COST_A * p_dg_actual**2 + config.DG_COST_B * p_dg_actual + (config.DG_COST_C if p_dg_actual > 0 else 0))
        cumulative_cost += step_cost
        
        # Store results
        history['t_in_c'].append(t_in)
        history['bess_soc'].append(soc)
        history['p_grid_kw'].append(p_grid_actual)
        history['p_dg_kw'].append(p_dg_actual)
        history['p_bess_kw'].append(p_bess_actual)
        history['p_pv_kw'].append(real_measurements['pv_kw'])
        total_load = real_measurements['uncontrollable_load_kw'] + (q_hvac_plan[k]/config.HVAC_COP)
        history['p_load_kw'].append(total_load)
        history['cost'].append(cumulative_cost)
        
    print("✅ Simulation complete.")
    plot_results(history, forecasts)

def plot_results(history, forecasts):
    """Generates plots to visualize the simulation outcome."""
    hours = np.arange(config.TOTAL_STEPS)
    
    # Figure 1: Thermal Performance
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(hours, history['t_in_c'], 'b-', lw=2, label='Indoor Temp (°C)')
    ax1.axhline(config.T_ZONE_MIN_C, color='k', linestyle='--', label='Comfort Band')
    ax1.axhline(config.T_ZONE_MAX_C, color='k', linestyle='--')
    ax1.set_xlabel('Hour of Day')
    ax1.set_ylabel('Temperature (°C)', color='b')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.set_title('Thermal Performance: Pre-cooling and Comfort Maintenance')
    ax1.grid(True)
    
    ax2 = ax1.twinx()
    ax2.plot(hours, forecasts['t_out_c'], 'r:', label='Outdoor Temp (°C)')
    ax2.set_ylabel('Outdoor Temp (°C)', color='r')
    ax2.tick_params(axis='y', labelcolor='r')
    fig.legend(loc="upper right", bbox_to_anchor=(1,1), bbox_transform=ax1.transAxes)
    
    # Figure 2: Electrical Power Dispatch
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 1, 1)
    plt.stackplot(hours, history['p_grid_kw'], history['p_pv_kw'], history['p_dg_kw'], history['p_bess_kw'],
                  labels=['Grid', 'PV', 'DG', 'BESS Discharge'],
                  colors=['gray', 'orange', 'red', 'green'])
    plt.plot(hours, history['p_load_kw'], 'k--', label='Total Load')
    plt.ylabel('Power (kW)')
    plt.title('Optimal Power Dispatch')
    plt.legend(loc='upper left')
    plt.grid(True)

    # Figure 3: BESS State of Charge
    plt.subplot(2, 1, 2)
    plt.plot(hours, np.array(history['bess_soc']) * 100, 'm-', label='BESS SoC (%)')
    plt.ylabel('State of Charge (%)')
    plt.xlabel('Hour of Day')
    plt.title('BESS Operation for Cost Arbitrage and Load Shaping')
    plt.grid(True)
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    run_simulation()