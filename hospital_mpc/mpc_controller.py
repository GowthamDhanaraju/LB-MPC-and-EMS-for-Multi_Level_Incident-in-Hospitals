# hospital_mpc/mpc_controller.py

import numpy as np
from scipy.optimize import minimize, Bounds, NonlinearConstraint
from . import config

class SupervisoryMPC:
    """
    Implements the Level 1 Supervisory MPC to create a 24-hour energy plan.
    """
    def __init__(self, forecasts):
        self.forecasts = forecasts
        self.steps = config.TOTAL_STEPS
        
        # Decision variables per timestep: [P_grid, P_dg, P_bess, Q_hvac]
        self.num_vars_per_step = 4

    def _objective_function(self, x):
        """
        The objective function J to be minimized, as defined in the proposal.
        """
        # Reshape the flat optimization vector 'x' into a 2D array
        plan = x.reshape((self.steps, self.num_vars_per_step))
        p_grid, p_dg, p_bess, q_hvac = plan.T

        # 1. Grid Cost
        grid_cost = np.sum(config.GRID_PRICE_TOU * p_grid)
        
        # 2. DG Cost (Quadratic)
        dg_cost = np.sum([
            config.DG_COST_A * p**2 + config.DG_COST_B * p + (config.DG_COST_C if p > 1e-3 else 0)
            for p in p_dg
        ])

        # 3. Battery Degradation Cost
        discharged_energy = np.sum(np.maximum(0, p_bess)) * (config.SUPERVISORY_TIMESTEP_MIN / 60.0)
        batt_deg_cost = discharged_energy * config.BATT_DEG_COST_PER_KWH
        
        # 4. Thermal Penalty Cost (as per proposal's objective function)
        t_in_trajectory = np.zeros(self.steps + 1)
        t_in_trajectory[0] = 23.0
        for k in range(self.steps):
            dt_hours = config.SUPERVISORY_TIMESTEP_MIN / 60.0
            t_out = self.forecasts['t_out_c'][k]
            internal_gain = self.forecasts['internal_gain_kw'][k]
            dT_in = ((t_out - t_in_trajectory[k]) / config.R_WALL_C_PER_KW + 
                     internal_gain + q_hvac[k]) * (dt_hours / config.C_MASS_KWH_PER_C)
            t_in_trajectory[k+1] = t_in_trajectory[k] + dT_in
        
        t_in_plan = t_in_trajectory[1:]
        
        temp_violations = np.maximum(0, config.T_ZONE_MIN_C - t_in_plan) + \
                          np.maximum(0, t_in_plan - config.T_ZONE_MAX_C)
        
        thermal_penalty = np.sum(temp_violations) * config.THERMAL_PENALTY_WEIGHT

        total_cost = grid_cost + dg_cost + batt_deg_cost + thermal_penalty
        return total_cost

    def _constraints(self, x):
        """Defines the power balance equality constraint."""
        plan = x.reshape((self.steps, self.num_vars_per_step))
        p_grid, p_dg, p_bess, q_hvac = plan.T
        
        p_pv = self.forecasts['pv_kw']
        p_uncontrollable = self.forecasts['uncontrollable_load_kw']
        p_hvac = q_hvac / config.HVAC_COP
        
        power_balance = p_pv + p_grid + p_dg + p_bess - p_uncontrollable - p_hvac
        
        return power_balance
        
    def create_optimal_plan(self):
        """Runs the optimization to find the 24-hour energy schedule."""
        lower_bounds = [0, 0, -config.BESS_MAX_POWER_KW, -50] * self.steps
        upper_bounds = [np.inf, config.DG_MAX_POWER_KW, config.BESS_MAX_POWER_KW, 50] * self.steps
        bounds = Bounds(lower_bounds, upper_bounds)

        # Power balance constraint must equal 0
        constraints = NonlinearConstraint(self._constraints, lb=0, ub=0)
                                          
        x0 = np.zeros(self.steps * self.num_vars_per_step)

        print("🚀 Starting Supervisory MPC optimization...")
        result = minimize(self._objective_function, x0, method='SLSQP',
                          bounds=bounds, constraints=constraints,
                          options={'disp': True, 'maxiter': 200})
        
        if result.success:
            print("✅ Optimization successful!")
            return result.x.reshape((self.steps, self.num_vars_per_step))
        else:
            print("⚠️ Optimization failed:", result.message)
            return None