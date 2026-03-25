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


def GWO_algorithm(num_solutions , dim , lb , ub , max_iter=500):

    # Initialize the grey wolf population
    x = np.random.uniform(lb, ub, (num_solutions, dim))
    # best_solution = None
    # best_fitness = float('inf')

    
    # Intialize Xalpha , Xbeta , and Xdelta
    Xalpha = np.zeros(dim)
    Xalpha_score = float('inf')
    Xbeta = np.zeros(dim)
    Xbeta_score = float('inf')
    Xdelta = np.zeros(dim)
    Xdelta_score = float('inf')
    fitness_history = []
    #Intialize a , A ,and C
    a = 2
    A = np.arange(-a , a)
    C = np.arange(0 , 2)

    # Calculate the fitness of each search agent and initialize Xα, Xβ, Xδ

    for i in range(max_iter):
        for j in range(num_solutions):
            fitness = objective_function(x[j])
            if fitness < Xalpha_score:
                Xdelta_score = Xbeta_score
                Xdelta = Xbeta.copy()
                Xbeta_score = Xalpha_score
                Xbeta = Xalpha.copy()
                Xalpha_score = fitness
                Xalpha = x[j].copy()
            else:
                if fitness < Xbeta_score:
                    Xdelta_score = Xbeta_score
                    Xdelta = Xbeta.copy()
                    Xbeta_score = fitness
                    Xbeta = x[j].copy()
                else:
                    if fitness < Xdelta_score:
                        Xdelta_score = fitness
                        Xdelta = x[j].copy()

    fitness_history.append(Xalpha_score)
                
# Main loop of GWO
    for t in range(max_iter):
        # a decrease linearly from 2 to 0
        a = 2 - t * (2 / max_iter)

        for i in range(num_solutions):
            for j in range(dim):
                r1 = np.random.random()
                r2 = np.random.random()

                A1 = 2 * a * r1 - a
                C1 = 2* r2
                D_alpha = abs(C1*Xalpha[j] - x)
                X1 = Xalpha[j] - A1*D_alpha


                r1 = np.random.random()
                r2 = np.random.random()
                A2 = 2*a*r1 - a
                C2 = 2*r2
                D_beta = abs(C2*Xbeta[j] - x)
                X2 = Xbeta[j] - A2*D_beta

                r1 = np.random.random()
                r2 = np.random.random()
                A3 = 2*a*r1 - a
                C3 = 2*r2
                D_delta = abs(C2*Xdelta[j] - x)
                X3 = Xdelta[j] - A2*D_beta

            x[i , j] = (X1 + X2 + X3 )/ 3

       # Uodate Xalpha ,Xbeta , Xdelta
        for j in range(num_solutions):
            fitness = objective_function(x[j])
            if fitness < Xalpha_score:
                Xdelta_score = Xbeta_score
                Xdelta = Xbeta.copy()
                Xbeta_score = Xalpha_score
                Xbeta = Xalpha.copy()
                Xalpha_score = fitness
                Xalpha = x[j].copy()
            else:
                if fitness < Xbeta_score:
                    Xdelta_score = Xbeta_score
                    Xdelta = Xbeta.copy()
                    Xbeta_score = fitness
                    Xbeta = x[j].copy()
                else:
                    if fitness < Xdelta_score:
                        Xdelta_score = fitness
                        Xdelta = x[j].copy()

        fitness_history.append(Xalpha_score)

    return Xalpha , Xalpha_score , fitness_history

    # Time complexity of GWO is O(N * D * T) where N is the number of search agents, D is the dimension of the problem, and T is the number of iterations.

    # Run the algorithm

    if __name__ == "__main__":
        best_pos , best_score = GWO_algorithm(num_solutions = 50 , dim = 10 , lb = -100 , ub =100 , max_iter =500)
        start_time = time.time()
        end_time = time.time()  
        print(f"Best position: {best_pos}")
        print(f"Best fitness: {best_score}")
        print("Execution time: ", end_time - start_time, " seconds")


        #plot convergence curve
        plt.figure()
        plt.plot(fitness_history ,linewidth=2 )
        plt.xlabel("Iteration")
        plt.ylabel("Best_fitness")
        plt.legend()
        plt.show()