import sys
import os
from datetime import datetime, timezone
import numpy as np
import time
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

print('loading base2 orbiter')
from base2 import orbiter, TimeConversion
print('loaded base2 orbiter')
print('loading a3 stuff')
from base3 import propagator, satellite, start_time_datetime, end_time_datetime
print('loaded a3 stuff')
### CGPD between SGP4, semi-implicit Euler and RK4, as a function of the step size
print('started plotting CGPD')

def compute_cgpd_rk(cgpd_timesteps, orbiter, TimeConversion, satellite, start_time_datetime, end_time, propagator):
    # Initialize a list to store CGPD values for each timestep
    cgpd_values_euler_rk = []
    cgpd_values_sgp4_rk = []

    # Loop through different time steps for the Euler integration
    for timestep in cgpd_timesteps:
        # Compute total simulation time in seconds
        stop_time = (end_time_datetime - start_time_datetime).total_seconds()

        ### SGP4-RK
        # SGP4 for CDGP SGP4-RK4
        print(f"CGPD: Started sgp4_propagator: t.step {timestep}")
        sgp4_positions, sgp4_velocities, _ = orbiter.sgp4_propagator(satellite, start_time_datetime, timestep, end_time)
        print(f"CGPD: Finished sgp4_propagator: t.step {timestep}")
        # Get the initial state from the SGP4 data
        initial_state = [sgp4_positions[0][0]*1000, sgp4_positions[0][1]*1000, sgp4_positions[0][2]*1000,
                         sgp4_velocities[0][0]*1000, sgp4_velocities[0][1]*1000, sgp4_velocities[0][2]*1000]

        # Compute the RK integrated positions from SGP4 initial state
        print(f"CGPD: Started RK4 integrator: t.step {timestep}. Init st: {initial_state}")
        rk_positions, _, _ = propagator.runge_kutta_integrator(initial_state, timestep, stop_time, propagator.gravitational_acceleration)
        print(f"CGPD: Finished passing to RK4 integrator: t.step {timestep}")
        # Calculate the position difference between SGP4 and Euler orbits
        min_length = min(len(sgp4_positions), len(rk_positions))  # Find the smaller length
        sgp4_positions_truncated = sgp4_positions[:min_length]       # Truncate SGP4 positions
        rk_positions_truncated = rk_positions[:min_length]     # Truncate Euler positions
        # Compute the difference and its magnitude
        position_diff_sgp4_rk = (sgp4_positions_truncated * 1000) - rk_positions_truncated  # Convert to meters
        # # Calculate the position difference between SGP4 and RK4 integrated orbits
        position_diff_magnitude_sgp4_rk = np.linalg.norm(position_diff_sgp4_rk, axis=1) 
        # Compute the RMS over time to get the CGPD
        cgpd_sgp4_rk = np.sqrt(np.mean(position_diff_magnitude_sgp4_rk**2))
        cgpd_values_sgp4_rk.append(cgpd_sgp4_rk)

        ### Euler-RK
        # Resetting SGP4 for Euler
        print(f"CGPD: Started sgp4_propagator for Euler: t.step {timestep}")
        sgp4_positions, sgp4_velocities, _ = orbiter.sgp4_propagator(satellite, start_time_datetime, timestep, end_time)
        print(f"CGPD: Finished sgp4_propagator for Euler: t.step {timestep}")
        # Get the initial state from the SGP4 data
        initial_state = [sgp4_positions[0][0]*1000, sgp4_positions[0][1]*1000, sgp4_positions[0][2]*1000,
                         sgp4_velocities[0][0]*1000, sgp4_velocities[0][1]*1000, sgp4_velocities[0][2]*1000]
        # Compute the Euler integrated positions from SGP4 initial state
        print(f"CGPD: Started euler integrator: t.step {timestep}. Init st: {initial_state}")
        euler_positions, _, _, _, _ = propagator.euler_integrator(initial_state, timestep, stop_time, propagator.gravitational_acceleration)
        print(f"CGPD: Finished euler integrator: t.step {timestep}")
        
        # Resetting SGP4 for RK4
        print(f"CGPD: Started sgp4_propagator for RK4: t.step {timestep}")
        sgp4_positions, sgp4_velocities, _ = orbiter.sgp4_propagator(satellite, start_time_datetime, timestep, end_time)
        print(f"CGPD: Finished sgp4_propagator for RK4: t.step {timestep}")
        # Get the initial state from the SGP4 data
        initial_state = [sgp4_positions[0][0]*1000, sgp4_positions[0][1]*1000, sgp4_positions[0][2]*1000,
                         sgp4_velocities[0][0]*1000, sgp4_velocities[0][1]*1000, sgp4_velocities[0][2]*1000]        
        # Compute the RK integrated positions from SGP4 initial state
        print(f"CGPD: Started RK4 integrator: t.step {timestep}. Init st: {initial_state}")
        rk_positions, _, _ = propagator.runge_kutta_integrator(initial_state, timestep, stop_time, propagator.gravitational_acceleration)
        print(f"CGPD: Finished passing to RK4 integrator: t.step {timestep}")

        # Calculate the position difference between SGP4 and Euler orbits
        min_length = min(len(euler_positions), len(rk_positions))  # Find the smaller length
        euler_positions_truncated = euler_positions[:min_length]       # Truncate SGP4 positions
        rk_positions_truncated = rk_positions[:min_length]     # Truncate Euler positions

        # Compute the difference and its magnitude
        position_diff_euler_rk = euler_positions_truncated - rk_positions_truncated  # euler already meters
        # # Calculate the position difference between SGP4 and Euler orbits
        position_diff_magnitude_euler_rk = np.linalg.norm(position_diff_euler_rk, axis=1) 
        
        # Compute the RMS over time to get the CGPD
        cgpd_euler_rk = np.sqrt(np.mean(position_diff_magnitude_euler_rk**2))
        cgpd_values_euler_rk.append(cgpd_euler_rk)

    return cgpd_values_euler_rk, cgpd_values_sgp4_rk, cgpd_timesteps

# Set the range of time steps (at least 10 different time steps and 2 orders of magnitude)
cgpd_rk_timesteps = [0.05, 0.1, 0.2, 0.5, 1, 2, 3, 5, 10, 20]
# cgpd_rk_timesteps = [0.5, 1, 2, 3, 5, 10, 20, 30, 50, 100]

# Compute the CGPD for different time steps
# cgpd_values_sgp4_rk, _ = compute_cgpd_sgp4_rk(cgpd_rk_timesteps, orbiter, TimeConversion, satellite, start_time_datetime, end_time_datetime, propagator)
cgpd_values_euler_rk, cgpd_values_sgp4_rk, _ = compute_cgpd_rk(cgpd_rk_timesteps, orbiter, TimeConversion, satellite, start_time_datetime, end_time_datetime, propagator)

# Plot the CGPD vs timestep
plt.figure(figsize=(10, 6))
plt.plot(cgpd_rk_timesteps, cgpd_values_sgp4_rk, marker='o', label="CGPD SGP4-RK4")
plt.plot(cgpd_rk_timesteps, cgpd_values_euler_rk, marker='o', label="CGPD Euler-RK4")
plt.xscale('log')
plt.yscale('log')
plt.xlabel('Time Step (s)')
plt.ylabel('Cumulative Global Position Difference (m)')
plt.title('Cumulative Global Position Difference (CGPD) vs Time Step')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("plots/3/AEX_CGPD.png", bbox_inches="tight")
plt.close()

print('finished plotting CGPD')
