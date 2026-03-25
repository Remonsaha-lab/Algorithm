import numpy as np
import random
import control
import time
import matplotlib.pyplot as plt

num = [1]
den = [1, 10, 20]
plant = control.tf(num, den)

# Simulation time
t = np.linspace(0, 10, 1000)
setpoint = np.ones_like(t)  # Step input

def simulate_pid(kp , ki , kd , plant , t , setpoint):
    """
    Creates a PID controller: C(s) = Kp + Ki/s + Kd*s
    Transfer function form: C(s) = (Kd*s^2 + Kp*s + Ki) / s
    Then computes the closed-loop step response.
    """
    pid_tf = control.tf([kd , kp , ki], [1, 0])  # PID controller transfer function
    closed_loop_tf = control.feedback(pid_tf * plant, 1)  # Closed-loop transfer function
    t, y = control.forced_response(closed_loop_tf, T=t , U =setpoint)
    return t, y


def objective_function(params):
    """
    Evaluates PID performance using ITAE (Integral of Time-weighted Absolute Error).
    Lower ITAE = better performance.
    """
    Kp, Ki, Kd = params

    try:
        t_sim, y = simulate_pid(Kp, Ki, Kd, plant, t, setpoint)
        error = setpoint - y
        dt = t_sim[1] - t_sim[0]

        # ITAE: Integral of Time * |error|
        itae = np.sum(t_sim * np.abs(error) * dt)

        # Penalize overshoot heavily (optional)
        overshoot = np.max(y) - 1.0
        if overshoot > 0:
            itae += 100 * overshoot

        # Penalize instability
        if np.any(np.abs(y) > 10):
            return 1e10

        return itae

    except Exception:
        return 1e10 

class Particle:
    def __init__(self , dim , bounds):
        self.position = np.array([np.random.uniform(bounds[d][0], bounds[d][1]) for d in range(dim)]) #initial position
        self.velocity = np.zeros(dim)
        self.best_position = self.position.copy()
        self.best_fitness = float('inf')

def PSO(objective_fun , dim , bounds , num_particles=50 , max_iter= 100 , w = 0.7 , c1 = 2 , c2 =2): # bounds mean the range of Kp, Ki, Kd
    """
    Particle Swarm Optimization

    Parameters:
    -----------
    objective_func : function to minimize
    dimensions     : number of variables (3 for Kp, Ki, Kd)
    bounds         : list of (min, max) tuples for each dimension
    n_particles    : swarm size
    max_iterations : number of iterations
    w              : inertia weight
    c1             : cognitive (personal best) coefficient
    c2             : social (global best) coefficient
    """

    # Intialize particles
    particles = [Particle(dim , bounds) for _ in range(num_particles)]
    swarm_best_position = None
    swarm_best_fitness = float('inf')

    fitness_history = []

    # Position intialization and fitness evaluation
    for particle in particles:
        particle.fitness = objective_fun(particle.position)
        particle.best_fitness = particle.fitness
        particle.best_position = particle.position.copy()

        if particle.fitness < swarm_best_fitness:
            swarm_best_fitness = particle.fitness
            swarm_best_position = particle.position.copy()

    # PSO main loop
    for i in range(max_iter):
        for particle in particles:
            # Update velocity
            r1 = np.random.random(dim)
            r2 = np.random.random(dim)
            particle.velocity = (w * particle.velocity
                + c1 * r1 * (particle.best_position - particle.position)
                + c2 * r2 * (swarm_best_position - particle.position))
            # Update position
            particle.position += particle.velocity

            # Update fitness
            particle.fitness = objective_fun(particle.position)
            if particle.fitness < particle.best_fitness:
                particle.best_fitness = particle.fitness
                particle.best_position = particle.position.copy()
            if particle.fitness < swarm_best_fitness:
                swarm_best_fitness = particle.fitness
                swarm_best_position = particle.position.copy()
        fitness_history.append(swarm_best_fitness)

        if (i + 1) % 10 == 0:
            print(f"Iteration {i + 1}: Best Fitness = {swarm_best_fitness} " f"Best_PID: Kp= {swarm_best_position[0]:.4f}, Ki={swarm_best_position[1]:.4f}, Kd={swarm_best_position[2]:.4f}")


    return swarm_best_position, swarm_best_fitness, fitness_history


if __name__ == "__main__":
    bounds = [
        (0, 100),  # Kp bounds
        (0, 100),  # Ki bounds
        (0, 100)   # Kd bounds
    ]

    start_time = time.time()
    best_gains, best_fitness, fitness_history = PSO(objective_fun=objective_function, dim=3, bounds=bounds, num_particles=100, max_iter=100, w=0.7, c1=2, c2=2)
    end_time = time.time()
    print(f"Optimization completed in {end_time - start_time:.2f} seconds.")

    kp_opt, ki_opt, kd_opt = best_gains
    print(f"  Optimized PID Gains:")
    print(f"    Kp = {kp_opt:.4f}")
    print(f"    Ki = {ki_opt:.4f}")
    print(f"    Kd = {kd_opt:.4f}")
    print(f"  Best ITAE = {best_fitness:.6f}")

    # Plotting
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    t_out, y = simulate_pid(kp_opt, ki_opt, kd_opt, plant, t, setpoint)
    axes[0].plot(t_out, y, 'b', linewidth=2, label='PSO tuned PID')
    axes[0].plot(t_out, setpoint, 'r--', linewidth=2, label='Setpoint')
    axes[0].set_title('Step Response with PSO-Tuned PID')
    axes[0].set_xlabel('Time (s)')
    axes[0].set_ylabel('Output')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(range(1, len(fitness_history) + 1), fitness_history)
    axes[1].set_title('Fitness History')
    axes[1].set_xlabel('Iteration')
    axes[1].set_ylabel('Best Fitness (ITAE)')
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()


