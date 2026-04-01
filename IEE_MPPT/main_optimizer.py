import matlab.engine
import numpy as np
import pandas as pd
from mealpy.swarm_based.GWO import OriginalGWO
from mealpy.swarm_based.AOA import OriginalAOA

print("Starting MATLAB Engine... This takes a few seconds.")
eng = matlab.engine.start_matlab()

scenarios_df = pd.read_csv("PV_GMPP_Results_SunPower_SPR305.xlsx")
final_dataset = []

def objective_function(solution):
    Kp , Ki , Kd = solution , solution , solution
    # Push the PID values to matlab workspace
    eng.workspace['Kp'] = float(Kp)
    eng.workspace['Ki'] = float(Ki)
    eng.workspace['Kd'] = float(Kd)
    # Run the simulink model
    eng.eval()

    # Pull the ITAE score from the matlab workspce
    itae_score = eng.DATA_GEN_1_Vref_PID_OPTIMISED()

    return itae_score

# Dataset generation loop
for row , index in scenarios_df.iterrows():
    print(f"Optimization scenerios {index + 1}..")
    # Push teh environment condition to matlab workspace
    eng.workspace['G_in'] = float(row['G1']) # Assuming uniform shading 
    eng.workspace['T'] = float(row['T'])
    eng.workspace['Vref_in'] = float(row['Vref'])
    
    bounds = {
        "lower_bound": [0.0, 0.0, 0.0],
        "upper_bound": [50.0, 10.0, 1.0]
    }
    # Buidl hybride GWO-AOA algorithm
    model = OriginalGWO(epoch = 100 , pop_size = 30)
    best_position , best_fitness , fitness_history = model.solve(objective_function, lb = bounds["lower_bound"], ub = bounds["upper_bound"])

    #save that final dataset
    final_dataset.append({
        'G1': row['G1'], 'G2': row['G2'], 'G3': row['G3'], 'T': row['T'],
        'Vref': row['Vref'],
        'Kp': best_position,
        'Ki': best_position,
        'Kd': best_position,
        'ITAE': best_fitness
    })

df_final = pd.DataFrame(final_dataset)
df_final.to_csv("PV_GMPP_Optimized_PID_Results.csv", index=False)
eng.quit()
