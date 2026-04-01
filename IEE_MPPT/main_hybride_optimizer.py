import numpy as np
import pandas as pd
import matlab.engine
from concurrent.futures import ThreadPoolExecutor 
import time
import math

# CONCURRENT HYBRIDE GWO-AOA OPTIMIZER

class HybrideOptimizer:
    def __init__(self, obj_func , bounds , pop_size = 30 , max_iter = 50): # pop_size is the number of search agents
        self.obj_func = obj_func
        self.lb = bounds["lower bounds"]
        self.ub = bounds["upper bounds"]
        self.pop_size = pop_size
        self.max_iter = max_iter

    def compute_MOA(self , t):
        moa_max = 0.2
        moa_min = 0.9
        return moa_min + (moa_max - moa_min) * (t / self.max_iter)
    def compute_MOP(self , t):
        alpha = 5
        return 1 - (t ** (1 / alpha)) / (self.max_iter ** (1 / alpha))

    def compute_GWO(self , t):
        return 2 - t * (2 / self.max_iter)
    
    def pack_centroid(self , Xalpha , Xbeta , Xdelta):
        return (Xalpha + Xbeta + Xdelta) / 3
    
    # Exploration Phase
    def AOA_explore(self , MOP , centroid , r2 ):
        if r2 < 0.5 :
            new_pos = (centroid / (MOP + 1e-10)) * ((self.ub - self.lb) * 0.5 + self.lb)
        else:
            new_pos = (centroid * MOP) * ((self.ub - self.lb) * 0.5 + self.lb)
        return new_pos

    ## Exploitation Phase
    def GWO_hunting(self , position_i , Xalpha , Xbeta , Xdelta , GWO):
        R1 = np.random.rand()
        R2 = np.random.rand()
        A1 , C1 = 2 * GWO * R1 - GWO , 2 * R2
        D_alpha = abs(C1 * Xalpha - position_i)
        X1 = Xalpha - A1 * D_alpha

        A2 , C2 = 2 * GWO * R1 - GWO , 2 * R2
        D_beta = abs(C2 * Xbeta - position_i)
        X2 = Xbeta - A2 * D_beta

        A3 , C3 = 2 * GWO * R1 - GWO , 2 * R2
        D_delta = abs(C3 * Xdelta - position_i)
        X3 = Xdelta - A3 * D_delta
        return (X1 + X2 + X3) / 3
    def AOA_exploit(self , MOP , centroid , r3):
        """Because MOP is small in late iterations, these moves are tiny
        → decimal-level precision on top of GWO's rough hunt position.
        """
        if r3 < 0.5:
            new_pos = centroid - MOP * ((self.ub - self.lb) * 0.5 + self.lb)
        else:
            new_pos = centroid + MOP * ((self.ub - self.lb) * 0.5 + self.lb)
        return new_pos

    # Main optimization
    def optimize(self):
        # Initialization
        positions = (np.random.uniform(0 , 1, (self.pop_size , self.dim)) * (self.ub - self.lb) + self.lb)
        fitness = np.full(self.pop_size , np.inf)
        Xalpha , Xbeta , Xdelta = np.zeros(self.dim) , np.zeros(self.dim) , np.zeros(self.dim)
        Xalpha_score , Xbeta_score , Xdelta_score = np.inf , np.inf , np.inf
        fitness_history = []

        for i in range(self.max_iter):
            MOA = self.compute_MOA(i)
            MOP = self.compute_MOP(i)
            GWO = self.compute_GWO(i)

            for j in range(self.pop_size):
                positions[j] = np.clip(positions[j] , self.lb , self.ub)
                fitness[j] = self.obj_func(positions[j])

                if fitness[j] < Xalpha_score:
                    Xdelta_score = Xbeta_score
                    Xdelta = Xbeta.copy()
                    Xbeta_score = Xalpha_score
                    Xbeta = Xalpha.copy()
                    Xalpha_score = fitness[j]
                    Xalpha = positions[j].copy()
                elif fitness[j] < Xbeta_score:
                    Xdelta_score = Xbeta_score
                    Xdelta = Xbeta.copy()
                    Xbeta_score = fitness[j]
                    Xbeta = positions[j].copy()
                elif fitness[j] < Xdelta_score:
                    Xdelta_score = fitness[j]
                    Xdelta = positions[j].copy()

            fitness_history.append(Xalpha_score)
            centroid = self.pack_centroid(Xalpha , Xbeta , Xdelta)
            for j in range(self.pop_size):
                r1 , r2 , r3 = np.random.rand() , np.random.rand() , np.random.rand()
                if r1 > MOA:
                    positions[j] = self.AOA_explore(MOP , centroid , r2)
                else:
                    positions[j] = self.GWO_hunting(positions[j] , Xalpha , Xbeta , Xdelta , GWO)
                    positions[j] = self.AOA_exploit(MOP , centroid , r3)
        return Xalpha , Xalpha_score , fitness_history


# Parallel computing and matlab engine integration
def optimize_single_scenario(scenario):
    """
    Connects your Concurrent Hybrid class to Member 3's MATLAB Simulink model.
    """
    row_idx = scenario['index']
    print(f"Worker started for Scenario {row_idx}...")
    
    # Start MATLAB engine for this specific parallel worker
    eng = matlab.engine.start_matlab()
    
    G_val = float(scenario['G1'])
    T_val = float(scenario['T'])
    Vref_target = float(scenario['Vref'])

    # THE REAL OBJECTIVE FUNCTION: Runs Simulink instead of pure math
    def evaluate_fitness_simulink(pid_gains):
        Kp, Ki, Kd = pid_gains, pid_gains, pid_gains
        
        eng.workspace['Kp_in'] = float(Kp)
        eng.workspace['Ki_in'] = float(Ki)
        eng.workspace['Kd_in'] = float(Kd)
        eng.workspace['G_in'] = G_val
        eng.workspace['T_in'] = T_val
        eng.workspace['Vref_in'] = Vref_target
        
        try:
            eng.eval("sim('luo_converter_model');", nargout=0)
            itae = eng.eval("ITAE_out(end)", nargout=1)
        except Exception:
            itae = 1e6 # Penalize unstable PID values that crash the simulation
            
        return itae

    # Setup the bounds based on the Luo Converter's realistic PID limits
    bounds = {
        'lower': [0.0, 0.0, 0.0],
        'upper': [50.0, 20.0, 1.0] 
    }
    
    # Initialize YOUR exact class with the Simulink objective function
    optimizer = Hybrid_GWO_AOA(
        obj_func=evaluate_fitness_simulink, 
        bounds=bounds, 
        pop_size=20, 
        max_iter=50
    )
    
    best_gains, best_itae = optimizer.optimize()
    
    eng.quit()
    print(f"Scenario {row_idx} completed! ITAE: {best_itae:.4f}")
    
    return {
        'Scenario_ID': row_idx,
        'G1': G_val, 'T': T_val, 'Vref': Vref_target,
        'Kp': best_gains, 'Ki': best_gains, 'Kd': best_gains,
        'ITAE': best_itae
    }


# Main execution block (Multiprocessing setup)
if __name__ == "__main__":
    start_time = time.time()
    
    print("Loading Member 3's dataset...")
    df_scenarios = pd.read_csv("member3_data.csv")
    df_scenarios['index'] = df_scenarios.index
    scenario_list = df_scenarios.to_dict('records')
    
    # Optional: Run just the first 2 rows to test before doing all 10,000
    # scenario_list = scenario_list[:2] 

    print(f"Starting Parallel Optimization for {len(scenario_list)} scenarios...")
    
    optimal_dataset = []
    # Leave 1-2 cores free so your computer doesn't freeze
    with ProcessPoolExecutor(max_workers=4) as executor:
        results = executor.map(optimize_single_scenario, scenario_list)
        for res in results:
            optimal_dataset.append(res)
            
    df_final = pd.DataFrame(optimal_dataset)
    df_final = df_final.sort_values(by='Scenario_ID')
    df_final.to_csv("DiffPID_Training_Data.csv", index=False)
    
    total_time = (time.time() - start_time) / 60
    print(f"\nOptimization Complete! Dataset generated in {total_time:.2f} minutes.")
        
