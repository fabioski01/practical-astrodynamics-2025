import sys
import os
from datetime import datetime, timezone
import numpy as np
import time
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

# Add the parent directory of 'a2' and 'a3' to sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)

print('loading a2.base orbiter')
from a2.base import orbiter, TimeConversion
print('loaded a2.base orbiter')
print('loading a3 stuff')
from base3 import propagator, satellite, start_time_datetime, end_time_datetime
print('loaded a3 stuff')
# # Read TLEs
# tle_file = "a3/tle.txt"  # Replace with the path to TLE file
# satellite = orbiter.read_tle_from_file(tle_file)

# # datetime.datetime.now(datetime.UTC)
# start_time_datetime = datetime(2024, 12, 10, 12, 00, 00, 00, tzinfo=timezone.utc) # my input
# end_time_datetime = datetime(2024, 12, 13, 8, 00, tzinfo=timezone.utc) # my input
# step = 10  # Time step input (seconds)
# # Define time range for propagation (start, end, and step in seconds)
# sgp4_positions, sgp4_velocities, sgp4_times = orbiter.sgp4_propagator(satellite, start_time_datetime, step, end_time_datetime)

#####################################
### ASSIGNMENT EXCELLENCE ###########
#####################################

# Compute total simulation time in seconds
stop_time = (end_time_datetime - start_time_datetime).total_seconds()

# # Initial state [x, y, z, vx, vy, vz] (position in meters, velocity in m/s)
# initial_state_integrator = [sgp4_positions[0][0]*1000, sgp4_positions[0][1]*1000, sgp4_positions[0][2]*1000, sgp4_velocities[0][0]*1000, sgp4_velocities[0][1]*1000, sgp4_velocities[0][2]*1000]  # Roughly a low Earth orbit
# # Implement an alternative integration algorithm
# rk_positions, rk_velocities, rk_times = propagator.runge_kutta_integrator(initial_state_integrator, time_step, stop_time, propagator.gravitational_acceleration)

# gpd_rk_timesteps = [0.1, 0.5]

# plt.figure(figsize=(10, 6))
# for timestep in gpd_rk_timesteps:
#     sgp4_positions, sgp4_velocities, sgp4_times = orbiter.sgp4_propagator(satellite, start_time_datetime, timestep, end_time_datetime)
#     # Convert Julian dates to elapsed time in seconds
#     times_seconds = (sgp4_times - sgp4_times[0]) * 86400
#     # apparently the initial state from sgp4 is also dependent on the timestep used
#     initial_state_euler = [sgp4_positions[0][0]*1000, sgp4_positions[0][1]*1000, sgp4_positions[0][2]*1000, sgp4_velocities[0][0]*1000, sgp4_velocities[0][1]*1000, sgp4_velocities[0][2]*1000]  # Roughly a low Earth orbit
#     float_initial_state = [float(value) for value in initial_state_euler]
#     print(f'A3 init states sgp4 at t.step {timestep} s: {float_initial_state}')

#     euler_positions, euler_velocities, _, _, _ = propagator.euler_integrator(initial_state_euler, timestep, stop_time, propagator.gravitational_acceleration)
#     # times_seconds = np.arange(0, stop_time + timestep, timestep)
#     # euler_magnitudes = np.linalg.norm(euler_positions, axis=1)
#     # plt.plot(times_seconds, euler_magnitudes, label=f"euler norm {timestep}s")
#     # plt.plot(times_seconds, euler_positions[:,0], label=f"euler x {timestep}s")
#     # plt.plot(times_seconds, euler_positions[:,1], label=f"euler y {timestep}s")
#     # plt.plot(times_seconds, euler_positions[:,2], label=f"euler z {timestep}s")
#     print(f'A3 init states eule at t.step {timestep} s: {euler_positions[0]}, {euler_velocities[0]}')

#     # Rerun bc initial states get changed
#     sgp4_positions, sgp4_velocities, sgp4_times = orbiter.sgp4_propagator(satellite, start_time_datetime, timestep, end_time_datetime)
#     # Convert Julian dates to elapsed time in seconds
#     times_seconds = (sgp4_times - sgp4_times[0]) * 86400
#     # apparently the initial state from sgp4 is also dependent on the timestep used
#     initial_state_rk = [sgp4_positions[0][0]*1000, sgp4_positions[0][1]*1000, sgp4_positions[0][2]*1000, sgp4_velocities[0][0]*1000, sgp4_velocities[0][1]*1000, sgp4_velocities[0][2]*1000]  # Roughly a low Earth orbit
#     rk_positions, rk_velocities, rk_times = propagator.runge_kutta_integrator(initial_state_rk, timestep, stop_time, propagator.gravitational_acceleration)
#     # rk_positions, rk_velocities, rk_times = propagator.runge_kutta_integrator([-269144.5875050897, 22928582.27670226, -18666902.618618477, -2666.875424213769, -1600.5896476667788, -1942.6458897253058], timestep, stop_time, propagator.gravitational_acceleration)
#     print(f'A3 init states rk at t.step {timestep} s: {rk_positions[0]}, {rk_velocities[0]}')

#     position_diff_rk_euler = euler_positions - rk_positions
#     position_diff_rk_sgp4 = (sgp4_positions*1000) - rk_positions # sgp4 output in km, convert to m!
    
#     gpd_rk_euler = np.linalg.norm(position_diff_rk_euler, axis=1)
#     gpd_rk_sgp4 = np.linalg.norm(position_diff_rk_sgp4, axis=1)

#     plt.plot(times_seconds, gpd_rk_euler, label=f"L2 norm RK-Euler for t.step {timestep}s")
#     plt.plot(times_seconds, gpd_rk_sgp4, label=f"L2 norm RK-SPG4 for t.step {timestep}s")
#     # plt.plot(times_seconds, position_diff[:, 0], label=f"diff x {timestep}s")
#     # plt.plot(times_seconds, position_diff[:, 1], label=f"diff y {timestep}s")
#     # plt.plot(times_seconds, position_diff[:, 2], label=f"diffz {timestep}s")

# plt.title("GPD between alternative integrator and SGP4 and Euler integrated orbit over time for different step sizes")
# plt.xlabel("Time (s)")
# plt.ylabel("Global Position Difference (m)")
# plt.yscale('log')
# plt.grid(True)
# plt.legend()
# plt.gca().yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
# plt.ticklabel_format(style='plain', axis='y')
# plt.tight_layout()
# plt.savefig("a3/plots/AEX_alternative_gpd_log.png", bbox_inches="tight")
# plt.close()

### CGPD
# Plot the CGPD as function of different step sizes used in your Euler integrator. Consider at least 10 different values of step size spanning at least 2 orders of magnitude. Please use the RMS over time of these quantities to compute the CGPD.
print('started plotting CGPD')

# def compute_cgpd_sgp4_rk(gpd_timesteps, orbiter, TimeConversion, satellite, start_time_datetime, end_time, propagator):
#     # Initialize a list to store CGPD values for each timestep
#     cgpd_values = []

#     # Loop through different time steps for the Euler integration
#     for timestep in gpd_timesteps:
#         print(f"Before passing to sgp4_propagator: {type(start_time_datetime)}, t.step {timestep}")
#         sgp4_positions, sgp4_velocities, sgp4_times = orbiter.sgp4_propagator(satellite, start_time_datetime, timestep, end_time)
#         print(f"After sgp4_propagator: {type(start_time_datetime)}, t.step {timestep}")
       
#         # Convert Julian dates to elapsed time in seconds
#         times_seconds = (sgp4_times - sgp4_times[0]) * 86400

#         # Get the initial state from the SGP4 data
#         initial_state = [sgp4_positions[0][0]*1000, sgp4_positions[0][1]*1000, sgp4_positions[0][2]*1000,
#                          sgp4_velocities[0][0]*1000, sgp4_velocities[0][1]*1000, sgp4_velocities[0][2]*1000]
#         # Compute total simulation time in seconds
#         stop_time = (end_time_datetime - start_time_datetime).total_seconds()
#         # Compute the Euler positions using the Euler integrator
#         rk_positions, _, _ = propagator.runge_kutta_integrator(initial_state, timestep, stop_time, propagator.gravitational_acceleration)

#         print(f'len sgp4_positions {len(sgp4_positions)}')
#         print(f'len rk_positions {len(rk_positions)}')
#         # Calculate the position difference between SGP4 and Euler orbits
#         min_length = min(len(sgp4_positions), len(rk_positions))  # Find the smaller length
#         sgp4_positions_truncated = sgp4_positions[:min_length]       # Truncate SGP4 positions
#         rk_positions_truncated = rk_positions[:min_length]     # Truncate Euler positions

#         # Compute the difference and its magnitude
#         position_diff = (sgp4_positions_truncated * 1000) - rk_positions_truncated  # Convert to meters
#         # # Calculate the position difference between SGP4 and Euler orbits
#         # position_diff = (sgp4_positions*1000) - euler_positions  # Convert to meters
#         position_diff_magnitude = np.linalg.norm(position_diff, axis=1) 
        
#         # Compute the RMS over time to get the CGPD
#         cgpd = np.sqrt(np.mean(position_diff_magnitude**2))
#         cgpd_values.append(cgpd)

#     return cgpd_values, gpd_timesteps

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
plt.savefig("a3/plots/AEX_CGPD.png", bbox_inches="tight")
plt.close()

print('finished plotting CGPD')
