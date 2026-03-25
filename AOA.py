import numpy as np
import random
import matplotlib.pyplot as plt
import time

def objective_function(x):
    """
    Example objective function: Sphere function.
    Minimum at (0, 0) with value 0.
    """
    return np.sum(x**2)

def AOA_algorithm(num_solutions , dim , lb , ub , max_iter=500):
    # Intiaize the AOA parameters
    alpha = 5
    u = 0.5
    moa_max = 0.2
    moa_min = 0.9
    epsilon = 1e-8
    # Initialize the population of solutions
    x = np.random.uniform(lb , ub , (num_solutions , dim))
    best_solution = None
    best_fitness = float("inf")
    fitness_history = []

    c_iter = 1

    while(c_iter < max_iter):
        # calculate best fitness function and find best solution
        for i in range(num_solutions):
            fitness = objective_function(x[i])
            if fitness < best_fitness:
                best_fitness = fitness
                best_solution = x[i].copy()
        fitness_history.append(best_fitness)

        # MOA (mathematical optimization algorithm) update
        MOA = moa_min + (moa_max - moa_min) * (c_iter / max_iter)
        # Update MOP (mathematical optimization probability)
        MOP = 1 - (c_iter ** (1 / alpha)) / (max_iter ** (1 / alpha))

        for i in range(num_solutions):
            for j in range(dim):
                r1 = random.uniform(0.0 , 1.0)
                r2 = random.uniform(0.0 , 1.0)
                r3 = random.uniform(0.0 , 1.0)

                if r1 > MOA :
                    # Exploration phase
                    if r2 > 0.5 :
                        x[i][j] = best_solution[j] * MOP * ((ub - lb) * u + lb)
                    else:
                        x[i][j] = best_solution[j] / (MOP + epsilon) * ((ub - lb) * u + lb)

                else:
                    # Exploitation phase
                    if r3 > 0.5:
                        x[i][j] = best_solution[j] + MOP * ((ub - lb) * u + lb)
                    else:
                        x[i][j] = best_solution[j] - MOP * ((ub - lb) * u + lb)


        c_iter += 1

    return best_solution , best_fitness , fitness_history

if __name__ == "__main__":
    num_solutions = 100
    dim = 30
    lb = -100
    ub = 100
    best_solution , best_fitness , fitness_history = AOA_algorithm(num_solutions , dim , lb , ub , max_iter=500)
    start_time = time.time()
    end_time = time.time()
    print("Best Solution: ", best_solution)
    print("Best Fitness: ", best_fitness)
    print("Execution Time: ", end_time - start_time, " seconds")

    # Plot convergence curve
    plt.plot(fitness_history)
    plt.title("AOA Convergence Curve")
    plt.xlabel("Iteration")
    plt.ylabel("Best Fitness")
    plt.grid()
    plt.show()
