import random
import numpy as np

#define the class of particles

class Particle:
    def __init__(self, position):
        self.position =position
        self.velocity = np.zeros_like(position) #initial velocity is zero
        self.best_position = np.copy(position)
        self.best_fitness = float('inf') #initial best fitness is infinity


def PSO(Objfunc, number_particles, Dim, iterations):
    swarm_best_position = None
    swarm_best_fitness = float('inf')
    particles = []

    # Position initialization & fitness evaluation
    for i in range(number_particles):
        position = np.random.uniform(-0.5, 0.5, Dim)  # random position between -0.5 and 0.5
        particle = Particle(position)

        # Evaluate initial fitness
        fitness = Objfunc(particle.position)
        particle.best_fitness = fitness

        if fitness < swarm_best_fitness:
            swarm_best_fitness = fitness
            swarm_best_position = np.copy(position)

        particles.append(particle)

    # PSO main loop
    for i in range(iterations):
        for particle in particles:
            # Update velocity
            w = 0.8
            c1 = 2
            c2 = 2
            r1 = random.random()
            r2 = random.random()
            particle.velocity = (w * particle.velocity
                + c1 * r1 * (particle.best_position - particle.position)
                + c2 * r2 * (swarm_best_position - particle.position))
            # Update position
            particle.position += particle.velocity
            # Update fitness
            fitness = Objfunc(particle.position)
            if fitness < particle.best_fitness:
                particle.best_fitness = fitness
                particle.best_position = np.copy(particle.position)
            if fitness < swarm_best_fitness:
                swarm_best_fitness = fitness
                swarm_best_position = np.copy(particle.position)

    return swarm_best_position, swarm_best_fitness 


def F1(x):
    return np.sum(x**2)

def F2(x):
    return np.max(np.abs(x))

objective_functions = {'F1': F1, 'F2': F2}

#Parameters
number_particles = 500
Dim = 10
iterations = 100
import time 
start_time = time.time()
for func_name, Objfunc in objective_functions.items():
        best_position, best_fitness = PSO(Objfunc, number_particles, Dim, iterations)
        print(f"Best position for {func_name}: {best_position}, Best fitness: {best_fitness}")
end_time = time.time()
print(f"Execution time: {end_time - start_time} seconds")

# TIme complexity: O(number_particles * iterations)
