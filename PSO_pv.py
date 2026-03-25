import numpy as np
import random
import control
import time
import matplotlib.pyplot as plt


def pv_power(D, irradiance_list):
    """
    Improved PV model using proper I-V curve shape.
    Creates realistic multiple-peak P-V curve under partial shading.
    """
    Isc      = 1.46 # short-circuit current at 1000 W/m²
    Voc      = 14.4 # open-circuit voltage per panel
    n_series = 4   
    Vmpp     = 12.0   # voltage at max power point
    Impp     = 1.33   # current at max power point

    # Total max voltage of series string
    V_total_max = n_series * Voc   # = 57.6 V

    # Operating voltage from duty cycle
    # D=0.1 → high voltage, D=0.9 → low voltage
    Vpv = V_total_max * (1 - D)

    # Voltage per panel
    V_panel = Vpv / n_series

    # ── Realistic current for each panel ──
    # Uses simplified I-V curve shape
    def panel_current(V, G):
        Isc_G = Isc * (G / 1000.0)
        if V <= 0:
            return Isc_G
        if V >= Voc:
            return 0.0
        n  = 1.3
        Vt = 0.026
        I  = Isc_G - Isc_G * (
            np.exp((V - Voc) / (n * Vt * 36)) -
            np.exp(-Voc      / (n * Vt * 36))
        )
        return max(0.0, I)

    I_s1 = min([panel_current(V_panel, irradiance_list[i]) for i in range(4)])
    I_s2 = min([panel_current(V_panel, irradiance_list[i]) for i in range(4, 8)])

    I_total = I_s1 + I_s2
    P       = Vpv * I_total
    return max(0.0, P)

    # String 1: panels 0-3 in series
    # Series constraint: same current flows through all
    # Current limited by weakest panel
    I_s1 = min([panel_current(V_panel, irradiance_list[i])
                for i in range(4)])

    # String 2: panels 4-7 in series
    I_s2 = min([panel_current(V_panel, irradiance_list[i])
                for i in range(4, 8)])

    # Parallel strings: currents add
    I_total = I_s1 + I_s2
    P = Vpv * I_total

    return max(0.0, P)

# Define shading case
# irradiance = [1000, 800, 800, 100, 100, 600, 600, 1000]  # Case 1
irradiance = np.random.uniform(100, 1000, 8)  # Random shading for testing

def objective_function(params):
    D = params[0]   # only 1 variable now
    P = pv_power(D, irradiance) 
    return -P       # PSO minimizes, so negate power to maximize it

class Particle:
    def __init__(self , dim , bounds):
        self.position = np.array([np.random.uniform(bounds[d][0], bounds[d][1]) for d in range(dim)]) #initial position
        self.velocity = np.zeros(dim)
        self.best_position = self.position.copy()
        self.best_fitness = float('inf')

def PSO(objective_fun, dim, bounds,
        num_particles=100, max_iter=1000, 
        w=0.4, c1=1.2, c2=2.0):

    # Create 8 particles at random D positions
    particles = [Particle(dim, bounds) for _ in range(num_particles)]

    swarm_best_position = None
    swarm_best_fitness  = float('inf')
    fitness_history     = []

    # Evaluate all particles at start
    for particle in particles:
        particle.fitness      = objective_fun(particle.position)
        particle.best_fitness  = particle.fitness
        particle.best_position = particle.position.copy()

        # Track who has best power in whole swarm
        if particle.fitness < swarm_best_fitness:
            swarm_best_fitness  = particle.fitness
            swarm_best_position = particle.position.copy()

    # Main PSO loop
    for i in range(max_iter):
        for particle in particles:

            r1 = np.random.random(dim)  # random 0-1
            r2 = np.random.random(dim)  # random 0-1

            # Velocity update 
            # 3 forces acting on each particle:
            #   1. Inertia       → keep going same direction
            #   2. Personal pull → go back to your best spot
            #   3. Social pull   → go toward group's best spot
            particle.velocity = (
                w  * particle.velocity
                + c1 * r1 * (particle.best_position - particle.position)
                + c2 * r2 * (swarm_best_position   - particle.position)
            )

            # Position update (Eq.7 from paper)
            particle.position += particle.velocity

            # Keep D inside valid range [0.1, 0.9]
            particle.position = np.clip(
                particle.position,
                [b[0] for b in bounds],
                [b[1] for b in bounds]
            )

            # Evaluate new position
            particle.fitness = objective_fun(particle.position)

            # Update personal best
            if particle.fitness < particle.best_fitness:
                particle.best_fitness  = particle.fitness
                particle.best_position = particle.position.copy()

            # Update swarm best
            if particle.fitness < swarm_best_fitness:
                swarm_best_fitness  = particle.fitness
                swarm_best_position = particle.position.copy()

        # Save best power each iteration (negate back to positive)
        fitness_history.append(-swarm_best_fitness)

        if (i + 1) % 100 == 0:
            print(f"Iter {i+1:4d} | Best D = {swarm_best_position[0]:.4f} "
                  f"| Power = {-swarm_best_fitness:.3f} W")

    return swarm_best_position, swarm_best_fitness, fitness_history



if __name__ == "__main__":
    bounds = [(0.1, 0.9)]   # D range

    start_time = time.time()
    best_gains, best_fitness, fitness_history = PSO(
        objective_fun=objective_function,
        dim=1, bounds=bounds,
        num_particles=8, max_iter=1000,
        w=0.4, c1=1.2, c2=2.0
    )
    end_time = time.time()

    best_D = best_gains[0]
    best_P = pv_power(best_D, irradiance)

    print(f"\nOptimization done in {end_time - start_time:.2f} sec")
    print(f"Best Duty Cycle D = {best_D:.4f}")
    print(f"Max Power Found   = {best_P:.3f} W")

     # ── Plot 1: Power vs Duty Cycle curve ──
    
    D_range = np.linspace(0.1, 0.9, 200)
    P_curve = [pv_power(d, irradiance) for d in D_range]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("PSO-MPPT | Case 1 Shading", fontweight='bold')

    axes[0].plot(D_range, P_curve, 'b-', linewidth=2, label='P-D Curve')
    axes[0].axvline(best_D, color='r', linestyle='--', label=f'Best D={best_D:.3f}')
    axes[0].scatter([best_D], [best_P], color='red', s=100, zorder=5,
                    label=f'Max P={best_P:.2f}W')
    axes[0].set_title('Power vs Duty Cycle')
    axes[0].set_xlabel('Duty Cycle D')
    axes[0].set_ylabel('Power (W)')
    axes[0].legend()
    axes[0].grid(True)

    # ── Plot 2: Convergence ──
    axes[1].plot(range(1, len(fitness_history) + 1), fitness_history, 'g-', linewidth=2, label='Best Power')
    axes[1].set_title('PSO Convergence')
    axes[1].set_xlabel('Iteration')
    axes[1].set_ylabel('Best Power (W)')
    axes[1].set_ylim([0, max(fitness_history) * 1.2])
    axes[1].legend()
    axes[1].grid(True)


    plt.tight_layout()
    plt.show()


