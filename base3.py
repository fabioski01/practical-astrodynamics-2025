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

from a2.base import orbiter, TimeConversion

'''
Assignment A3
Objectives: This assignment intends to challenge you to implement numerical integration yourself.
Use of libraries: You must not use any ODE library, numerical integration routine, or any other implementation of an integrator that is not authored by you.
Reporting differences:
You will be asked to compute the global position difference (GPD) and cumulative global position difference (CGPD). Please use the L2 norm to compute the GPD and the RMS over time of these quantities to compute the CGPD.
'''

# Read TLEs
tle_file = "a3/tle.txt"  # Replace with the path to TLE file
print('A3: creating satellite')
satellite = orbiter.read_tle_from_file(tle_file)

# datetime.datetime.now(datetime.UTC)
start_time_datetime = datetime(2024, 12, 10, 12, 00, 00, 00, tzinfo=timezone.utc) # my input
end_time_datetime = datetime(2024, 12, 13, 8, 00, tzinfo=timezone.utc) # my input
step = 10  # Time step input (seconds)

class propagator:
    def __init__(self, mass=5.972e24, gravitational_constant=6.67430e-11):
        """
        Initializes the propagator with the mass of the gravitational body.
        
        Args:
            mass (float): Mass of the gravitational body (in kg). Default is Earth's mass.
            gravitational_constant (float): Gravitational constant (in m^3 kg^-1 s^-2). Default is the standard value.
        """
        self.mass = mass
        self.G = gravitational_constant

    @staticmethod
    def gravitational_acceleration(position, mass=5.972e24):
        """
        Compute the 3D gravitational acceleration due to a point mass.
        
        Args:
            position (np.ndarray): A 3-element array or list [x, y, z] representing the position vector (in meters).
            mass (float): The mass of the gravitational body (in kilograms). Defaults to the mass of the Earth.
        
        Returns:
            np.ndarray: A 3-element array representing the gravitational acceleration vector (in m/s^2).
        """
        # Gravitational constant (m^3 kg^-1 s^-2)
        G = 6.67430e-11
        
        # Compute the norm of the position vector
        r = np.linalg.norm(position)
        
        if r == 0:
            raise ValueError("Position vector cannot be the zero vector.")
        
        # Gravitational acceleration vector
        acceleration = -G * mass / r**3 * np.array(position)
        
        return acceleration

    def euler_integrator(initial_state, time_step, stop_time, acceleration_function):
        """
        Integrates the spacecraft's state using the Euler method and also measures the total computation time.
        
        Args:
            initial_state (list): Initial state vector [x, y, z, vx, vy, vz] in meters and m/s.
            time_step (float): Time step for integration in seconds.
            stop_time (float): Total simulation time in seconds.
            acceleration_function (function): Function to compute the 3D gravitational acceleration based on position.
        
        Returns:
            tuple: (positions, velocities, times, total_cpu_time, avg_time_per_step)
                - positions (numpy array): Array of positions over time.
                - velocities (numpy array): Array of velocities over time.
                - times (numpy array): Array of time steps.
                - total_cpu_time (float): Total computation time in seconds.
                - avg_time_per_step (float): Average computation time per integration step in seconds.
        """
        # Record the start time
        start_time = time.time()
        
        # Initialize state
        state = initial_state
        current_time = 0.0

        # Initialize lists to store time, position, and velocity
        times = [current_time]  # Include initial time
        positions = [state[:3]]  # Include initial position
        velocities = [state[3:]]  # Include initial velocity

        # Perform Euler integration until stop_time is reached
        while current_time < stop_time:
            # Compute gravitational acceleration (a function you define)
            acceleration = acceleration_function(state[:3])  # Assuming first 3 are position
            
            # Update position and velocity using Euler method
            state[3:] = [state[3] + acceleration[0] * time_step,
                        state[4] + acceleration[1] * time_step,
                        state[5] + acceleration[2] * time_step]
            state[:3] = [state[0] + state[3] * time_step,
                        state[1] + state[4] * time_step,
                        state[2] + state[5] * time_step]
            
            # Store the current state (time, position, velocity)
            times.append(current_time)
            positions.append(state[:3])  # Position: x, y, z
            velocities.append(state[3:])  # Velocity: vx, vy, vz
            
            # Increment time
            current_time += time_step

        # Convert lists to numpy arrays for easier manipulation later
        times = np.array(times)
        positions = np.array(positions)
        velocities = np.array(velocities)

        # Record the end time
        end_time = time.time()

        # Calculate total CPU time (in seconds)
        total_cpu_time = end_time - start_time

        # Calculate the average computational time per integration step
        num_steps = len(times)
        avg_time_per_step = total_cpu_time / num_steps if num_steps > 0 else 0

        # Return the separate arrays for positions, velocities, and times, along with the CPU timing information
        return positions, velocities, times, total_cpu_time, avg_time_per_step
    
    @staticmethod
    def runge_kutta_integrator(self, initial_state, time_step, stop_time, acceleration_function):
        """
        Integrates the spacecraft's state using the 4th-order Runge-Kutta method.

        Args:
            initial_state (list): Initial state vector [x, y, z, vx, vy, vz] in meters and m/s.
            time_step (float): Time step for integration in seconds.
            stop_time (float): Total simulation time in seconds.
            acceleration_function (function): Function to compute the 3D gravitational acceleration based on position.

        Returns:
            tuple: (positions, velocities, times)
                - positions (numpy array): Array of positions over time.
                - velocities (numpy array): Array of velocities over time.
                - times (numpy array): Array of time steps.
        """
        print(f'RK initial state {initial_state}')
        # Initialize state
        state = np.array(initial_state, dtype=np.float64)
        current_time = 0.0

        # Initialize lists to store time, position, and velocity
        times = [current_time]
        positions = [state[:3]]
        velocities = [state[3:]]

        # Integration loop
        while current_time < stop_time:
            # Compute Runge-Kutta coefficients
            k1 = propagator.compute_derivatives(state, acceleration_function)
            k2 = propagator.compute_derivatives(state + 0.5 * time_step * k1, acceleration_function)
            k3 = propagator.compute_derivatives(state + 0.5 * time_step * k2, acceleration_function)
            k4 = propagator.compute_derivatives(state + time_step * k3, acceleration_function)

            # Update the state
            state = state + (time_step / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

            # Store the new state
            current_time += time_step
            times.append(current_time)
            positions.append(state[:3])
            velocities.append(state[3:])

        # Convert lists to numpy arrays
        times = np.array(times)
        positions = np.array(positions)
        velocities = np.array(velocities)

        return positions, velocities, times

    @staticmethod
    def compute_derivatives(self, state, acceleration_function):
        """
        Computes the derivatives (velocity and acceleration) for the state vector.

        Args:
            state (numpy array): State vector [x, y, z, vx, vy, vz].
            acceleration_function (function): Function to compute the 3D gravitational acceleration based on position.

        Returns:
            numpy array: Derivatives [vx, vy, vz, ax, ay, az].
        """
        position = state[:3]
        velocity = state[3:]
        acceleration = acceleration_function(position)
        return np.concatenate((velocity, acceleration))
    
### Assess the different between the integrated and SGP4 orbits
### CGPD
# Plot the CGPD as function of different step sizes used in your Euler integrator. Consider at least 10 different values of step size spanning at least 2 orders of magnitude. Please use the RMS over time of these quantities to compute the CGPD.
# Define the function to compute CGPD
def compute_cgpd(gpd_timesteps, orbiter, TimeConversion, satellite, start_time_datetime, end_time, propagator):
    # Initialize a list to store CGPD values for each timestep
    cgpd_values = []

    # Loop through different time steps for the Euler integration
    for timestep in gpd_timesteps:
        print(f"Before passing to sgp4_propagator: {type(start_time_datetime)}, t.step {timestep}")
        sgp4_positions, sgp4_velocities, sgp4_times = orbiter.sgp4_propagator(satellite, start_time_datetime, timestep, end_time)
        print(f"After sgp4_propagator: {type(start_time_datetime)}, t.step {timestep}")
       
        # Convert Julian dates to elapsed time in seconds
        times_seconds = (sgp4_times - sgp4_times[0]) * 86400

        # Get the initial state from the SGP4 data
        initial_state = [sgp4_positions[0][0]*1000, sgp4_positions[0][1]*1000, sgp4_positions[0][2]*1000,
                         sgp4_velocities[0][0]*1000, sgp4_velocities[0][1]*1000, sgp4_velocities[0][2]*1000]
        # Compute total simulation time in seconds
        stop_time = (end_time_datetime - start_time_datetime).total_seconds()
        # Compute the Euler positions using the Euler integrator
        euler_positions, _, _, _, _ = propagator.euler_integrator(initial_state, timestep, stop_time, propagator.gravitational_acceleration)

        # Calculate the position difference between SGP4 and Euler orbits
        min_length = min(len(sgp4_positions), len(euler_positions))  # Find the smaller length
        sgp4_positions_truncated = sgp4_positions[:min_length]       # Truncate SGP4 positions
        euler_positions_truncated = euler_positions[:min_length]     # Truncate Euler positions

        # Compute the difference and its magnitude
        position_diff = (sgp4_positions_truncated * 1000) - euler_positions_truncated  # Convert to meters
        # # Calculate the position difference between SGP4 and Euler orbits
        # position_diff = (sgp4_positions*1000) - euler_positions  # Convert to meters
        position_diff_magnitude = np.linalg.norm(position_diff, axis=1) 
        
        # Compute the RMS over time to get the CGPD
        cgpd = np.sqrt(np.mean(position_diff_magnitude**2))
        cgpd_values.append(cgpd)

    return cgpd_values, gpd_timesteps

if __name__ == "__main__":

    # Define time range for propagation (start, end, and step in seconds)
    print('A3: propagating sgp4')
    sgp4_positions, sgp4_velocities, sgp4_times = orbiter.sgp4_propagator(satellite, start_time_datetime, step, end_time_datetime)
    # Compute total simulation time in seconds
    stop_time = (end_time_datetime - start_time_datetime).total_seconds()

    # Initial state [x, y, z, vx, vy, vz] (position in meters, velocity in m/s)
    initial_state_euler = [sgp4_positions[0][0]*1000, sgp4_positions[0][1]*1000, sgp4_positions[0][2]*1000, sgp4_velocities[0][0]*1000, sgp4_velocities[0][1]*1000, sgp4_velocities[0][2]*1000]  # Roughly a low Earth orbit

    # # Run the Euler integrator
    euler_positions, euler_velocities, euler_times, total_cpu_time, avg_time_per_step = propagator.euler_integrator(initial_state_euler, step, stop_time, propagator.gravitational_acceleration)

    # GLOBAL POSITION DIFFERENCE
    # You will be asked to compute the global position difference (GPD) and cumulative global position difference (CGPD). Please use the L2 norm to compute the GPD and the RMS over time of these quantities to compute the CGPD.

    # Clear the current figure and axes
    plt.clf()
    plt.close('all')

    print('start plotting GPD')
    gpd_timesteps = [0.1, 0.5, 1]

    plt.figure(figsize=(10, 6))
    for timestep in gpd_timesteps:
        sgp4_positions, sgp4_velocities, sgp4_times = orbiter.sgp4_propagator(satellite, start_time_datetime, timestep, end_time_datetime)
        # Convert Julian dates to elapsed time in seconds
        times_seconds = (sgp4_times - sgp4_times[0]) * 86400
        # apparently the initial state from sgp4 is also dependent on the timestep used
        initial_state = [sgp4_positions[0][0]*1000, sgp4_positions[0][1]*1000, sgp4_positions[0][2]*1000, sgp4_velocities[0][0]*1000, sgp4_velocities[0][1]*1000, sgp4_velocities[0][2]*1000]  # Roughly a low Earth orbit
        float_initial_state = [float(value) for value in initial_state]
        print(f'init states sgp4 at t.step {timestep} s: {float_initial_state}')

        euler_positions, euler_velocities, _, _, _ = propagator.euler_integrator(initial_state, timestep, stop_time, propagator.gravitational_acceleration)
        # times_seconds = np.arange(0, stop_time + timestep, timestep)
        # euler_magnitudes = np.linalg.norm(euler_positions, axis=1)
        # plt.plot(times_seconds, euler_magnitudes, label=f"euler norm {timestep}s")
        # plt.plot(times_seconds, euler_positions[:,0], label=f"euler x {timestep}s")
        # plt.plot(times_seconds, euler_positions[:,1], label=f"euler y {timestep}s")
        # plt.plot(times_seconds, euler_positions[:,2], label=f"euler z {timestep}s")
        print(f'init states eule at t.step {timestep} s: {euler_positions[0]}, {euler_velocities[0]}')

        position_diff = (sgp4_positions*1000) - euler_positions # sgp4 output in km, convert to m!
        position_diff_magnitude = np.linalg.norm(position_diff, axis=1)
        plt.plot(times_seconds, position_diff_magnitude, label=f"L2 norm for t.step {timestep}s")
        # plt.plot(times_seconds, position_diff[:, 0], label=f"diff x {timestep}s")
        # plt.plot(times_seconds, position_diff[:, 1], label=f"diff y {timestep}s")
        # plt.plot(times_seconds, position_diff[:, 2], label=f"diffz {timestep}s")

    plt.title("GPD between integrated and SGP4 orbit over time for different step sizes")
    plt.xlabel("Time (s)")
    plt.ylabel("Global Position Difference (m)")
    plt.grid(True)
    plt.legend()
    plt.gca().yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    plt.ticklabel_format(style='plain', axis='y')
    plt.tight_layout()
    plt.savefig("a3/plots/GPD.png", bbox_inches="tight")
    plt.close()

    print('end of GPD plots')
    print('started plotting euler integrated position magnitude')

    # Plot and save Euler Position Magnitude
    plt.figure(figsize=(10, 6))
    for timestep in gpd_timesteps:
        sgp4_positions, sgp4_velocities, sgp4_times = orbiter.sgp4_propagator(satellite, start_time_datetime, timestep, end_time_datetime)
        # Convert Julian dates to elapsed time in seconds
        times_seconds = (sgp4_times - sgp4_times[0]) * 86400
        # sgp4_magnitudes = np.linalg.norm(sgp4_positions*1000, axis=1) # sgp4 is in km, convert to m!
        # plt.plot(times_seconds, sgp4_magnitudes, label=f"sgp4 norm {timestep} s")
        # plt.plot(times_seconds, sgp4_positions[:,0]*1000, label=f"sgp4 x {timestep} s")
        # plt.plot(times_seconds, sgp4_positions[:,1]*1000, label=f"sgp4 y {timestep} s")
        # plt.plot(times_seconds, sgp4_positions[:,2]*1000, label=f"sgp4 z {timestep} s")

        # maybe the initial state from sgp4 is also dependent on the timestep used 
        initial_state = [sgp4_positions[0][0]*1000, sgp4_positions[0][1]*1000, sgp4_positions[0][2]*1000, sgp4_velocities[0][0]*1000, sgp4_velocities[0][1]*1000, sgp4_velocities[0][2]*1000]  # Roughly a low Earth orbit
        float_initial_state = [float(value) for value in initial_state]
        print(f'init states sgp4 at t.step {timestep} s: {float_initial_state}')
        
        euler_positions, _, _, _, _ = propagator.euler_integrator(initial_state, timestep, stop_time, propagator.gravitational_acceleration)
        # times_seconds = np.arange(0, stop_time + timestep, timestep)
        euler_magnitudes = np.linalg.norm(euler_positions, axis=1)
        plt.plot(times_seconds, euler_magnitudes, label=f"Position magnitude at t.step {timestep}s")
        # plt.plot(times_seconds, euler_positions[:,0], label=f"x {timestep}s")
        # plt.plot(times_seconds, euler_positions[:,1], label=f"y {timestep}s")
        # plt.plot(times_seconds, euler_positions[:,2], label=f"z {timestep}s")

    plt.title("Integrated (Euler) Orbit Position Magnitude over time for different step sizes")
    plt.xlabel("Time (s)")
    plt.ylabel("Position Magnitude (m)")
    plt.grid(True)
    plt.legend()
    plt.gca().yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    plt.ticklabel_format(style='plain', axis='y')
    plt.tight_layout()
    plt.savefig("a3/plots/euler_position_magnitude.png", bbox_inches="tight")
    plt.close()

    print('finished plotting euler integrated position magnitude')
    
    # Plot the CGPD as function of different step sizes used in your Euler integrator. Consider at least 10 different values of step size spanning at least 2 orders of magnitude. Please use the RMS over time of these quantities to compute the CGPD.
    print('started plotting CGPD')
    # Set the range of time steps (at least 10 different time steps and 2 orders of magnitude)
    gpd_timesteps = [0.05, 0.1, 0.2, 0.5, 1, 2, 3, 5, 10, 20]

    # Compute the CGPD for different time steps
    cgpd_values, gpd_timesteps = compute_cgpd(gpd_timesteps, orbiter, TimeConversion, satellite, start_time_datetime, end_time_datetime, propagator)

    # Plot the CGPD vs timestep
    plt.figure(figsize=(10, 6))
    plt.plot(gpd_timesteps, cgpd_values, marker='o', label="CGPD")
    plt.xscale('log')
    # plt.yscale('log')
    plt.xlabel('Time Step (s)')
    plt.ylabel('Cumulative Global Position Difference (m)')
    plt.title('Cumulative Global Position Difference (CGPD) vs Time Step')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("a3/plots/CGPD.png", bbox_inches="tight")
    plt.close()

    print('finished plotting CGPD')
