import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import sys
import os
from datetime import datetime, timezone
from sgp4.conveniences import sat_epoch_datetime
import time
from base2 import orbiter
from base4 import disturbances

"""
Part 5: fit the initial state with gradient descent, so that the integrated orbit
(central gravity and J2) follows the SGP4 orbit as closely as possible.
"""

# Read TLEs
tle_file = "tle.txt"  # Replace with the path to TLE file
print('A5: creating satellite')
satellite = orbiter.read_tle_from_file(tle_file)

# datetime.datetime.now(datetime.UTC)
start_time_datetime = datetime(2024, 12, 10, 12, 00, 00, 00, tzinfo=timezone.utc) # my input
end_time_datetime = datetime(2024, 12, 11, 12, 00, tzinfo=timezone.utc) # my input
step = 10  # Time step input (seconds)
stop_time = (end_time_datetime - start_time_datetime).total_seconds()

class OrbitOptimizer:
    def rk4_integrator(self, initial_state, time_step, stop_time, acceleration_function):
        """
        A Runge-Kutta 4th order integrator for orbit propagation.

        :param initial_state: Initial state vector [x, y, z, vx, vy, vz].
        :param time_step: Integration time step in seconds.
        :param stop_time: Total simulation time in seconds.
        :param acceleration_function: Function to compute acceleration.
        :return: Tuple of (positions, velocities, times, total_cpu_time, avg_time_per_step).
        """
        import time
        start_time = time.time()
        state = np.array(initial_state, dtype=float)
        num_steps = int(np.floor(stop_time / time_step + 1e-6)) + 1  # including the initial state

        times = np.zeros(num_steps)
        positions = np.zeros((num_steps, 3))
        velocities = np.zeros((num_steps, 3))

        times[0] = 0.0
        positions[0] = state[:3]
        velocities[0] = state[3:]

        for step in range(1, num_steps):
            k1_v = acceleration_function(state[:3]) * time_step
            k1_r = state[3:] * time_step

            k2_v = acceleration_function(state[:3] + 0.5 * k1_r) * time_step
            k2_r = (state[3:] + 0.5 * k1_v) * time_step

            k3_v = acceleration_function(state[:3] + 0.5 * k2_r) * time_step
            k3_r = (state[3:] + 0.5 * k2_v) * time_step

            k4_v = acceleration_function(state[:3] + k3_r) * time_step
            k4_r = (state[3:] + k3_v) * time_step

            state[3:] += (k1_v + 2 * k2_v + 2 * k3_v + k4_v) / 6.0
            state[:3] += (k1_r + 2 * k2_r + 2 * k3_r + k4_r) / 6.0

            times[step] = step * time_step
            positions[step] = state[:3]
            velocities[step] = state[3:]

        total_cpu_time = time.time() - start_time
        avg_time_per_step = total_cpu_time / num_steps

        return positions, velocities, times, total_cpu_time, avg_time_per_step

    def new_euler_integrator(self, initial_state, time_step, stop_time, acceleration_function):
            """
            A new Euler integrator function to integrate the orbit.

            :param initial_state: Initial state vector [x, y, z, vx, vy, vz].
            :param time_step: Integration time step in seconds.
            :param stop_time: Total simulation time in seconds.
            :param acceleration_function: Function to compute acceleration.
            :return: Tuple of (positions, velocities, times, total_cpu_time, avg_time_per_step).
            """
            import time
            start_time = time.time()
            state = np.array(initial_state, dtype=float)
            num_steps = int(np.floor(stop_time / time_step + 1e-6)) + 1  # including the initial state

            times = np.zeros(num_steps)
            positions = np.zeros((num_steps, 3))
            velocities = np.zeros((num_steps, 3))

            times[0] = 0.0
            positions[0] = state[:3]
            velocities[0] = state[3:]

            for step in range(1, num_steps):
                acceleration = acceleration_function(state)
                state[3:] += acceleration * time_step
                state[:3] += state[3:] * time_step

                times[step] = step * time_step
                positions[step] = state[:3]
                velocities[step] = state[3:]

            total_cpu_time = time.time() - start_time
            avg_time_per_step = total_cpu_time / num_steps

            return positions, velocities, times, total_cpu_time, avg_time_per_step

    def __init__(self, satellite, start_time_datetime, end_time_datetime, integration_function, initial_state, step_size):
        self.satellite = satellite
        self.start_time_datetime = start_time_datetime
        self.end_time_datetime = end_time_datetime
        self.integration_function = integration_function
        self.initial_state = initial_state
        self.step_size = step_size
        self.sgp4_positions, self.sgp4_velocities, self.sgp4_times = self._generate_sgp4_data()
        self.stop_time = (self.end_time_datetime - self.start_time_datetime).total_seconds() # for the new integrator

    def _generate_sgp4_data(self):
        # print(self.satellite) # ok
        # print(self.start_time_datetime) # ok
        # print(self.step_size) # ok
        # print(self.end_time_datetime) # ok
        sgp4_positions, sgp4_velocities, sgp4_times = orbiter.sgp4_propagator(
            self.satellite, self.start_time_datetime, self.step_size, self.end_time_datetime)
        return sgp4_positions * 1000, sgp4_velocities * 1000, sgp4_times

    def update_time_step(self, new_step_size):
        self.step_size = new_step_size
        self.sgp4_positions, self.sgp4_velocities, self.sgp4_times = self._generate_sgp4_data()

    def assess_time_step_effect(self, time_steps, learning_rate=1e-4, max_iterations=1500, grad_tolerance=1e-6, CGPD_tolerance=3000):
        total_cpu_times = []
        avg_iteration_times = []
        optimized_cgpds = []

        # This is just for the filename
        if self.integration_function == self.rk4_integrator:
            integrator_name = 'RK4'
        elif self.integration_function == self.new_euler_integrator:
            integrator_name = 'Euler'
        else:
            integrator_name = 'WrongIntegrator'

        for time_step in time_steps:
            print(f"Assessing time step: {time_step} seconds with {integrator_name}")
            self.update_time_step(time_step)

            start_time = time.time()
            optimized_state, optimized_cgpd, _, _, avg_iteration_time = self.gradient_descent(
                learning_rate=learning_rate, max_iterations=max_iterations, grad_tolerance=grad_tolerance, CGPD_tolerance=CGPD_tolerance
            )
            total_cpu_time = time.time() - start_time

            total_cpu_times.append(total_cpu_time)
            avg_iteration_times.append(avg_iteration_time)
            optimized_cgpds.append(optimized_cgpd)

        # Plot CPU time and average iteration time vs. time step
        fig, ax1 = plt.subplots()

        ax1.set_xlabel('Integration Time Step (s)')
        ax1.set_xscale('log')
        ax1.set_ylabel('Total CPU Time (s)', color='tab:blue')
        ax1.plot(time_steps, total_cpu_times, label='Total CPU Time', color='tab:blue', marker='o')
        ax1.tick_params(axis='y', labelcolor='tab:blue')
        ax1.grid()

        ax2 = ax1.twinx()
        ax2.set_ylabel('Avg. Time per Iteration (s)', color='tab:orange')
        ax2.plot(time_steps, avg_iteration_times, label='Avg. Iteration Time', color='tab:orange', marker='s')
        ax2.tick_params(axis='y', labelcolor='tab:orange')
        plt.title(f'Effect of Time Step on CPU Time and Iteration Time using {integrator_name} integrator.\nLR: {learning_rate}, #iter: {max_iterations}, Gr tol: {grad_tolerance}, CGPD tol: {CGPD_tolerance} m')
        # plt.title('Effect of Time Step on CPU Time and Iteration Time')
        plt.tight_layout()
        title = (f'plots/5/AEX_step_vs_cpu_time_{integrator_name}_{max_iterations}_{learning_rate}.png')
        plt.savefig(title)
        print(f"aex5: Saved plot as {title}")
        plt.close()

        # Plot CGPD vs. time step
        plt.figure()
        plt.plot(time_steps, optimized_cgpds, marker='o', linestyle='-')
        plt.xlabel('Integration Time Step (s)')
        plt.xscale('log')
        plt.ylabel('Optimized CGPD (m)')
        plt.yscale('log')
        # plt.title('Effect of Time Step on CGPD')
        plt.title(f'Effect of Time Step on CGPD using {integrator_name} integrator.\nLR: {learning_rate}, #iter: {max_iterations}, Gr tol: {grad_tolerance}, CGPD tol: {CGPD_tolerance} m')
        plt.grid()
        title = (f'plots/5/AEX_step_vs_cgpd_{integrator_name}_{max_iterations}_{learning_rate}.png')
        plt.savefig(title)
        print(f"aex5: Saved plot as {title}")
        plt.close()

        # Plot CPU time vs. CGPD
        plt.figure()
        plt.plot(optimized_cgpds, total_cpu_times, marker='o', linestyle='-')
        plt.xlabel('Optimized CGPD (m)')
        plt.ylabel('Total CPU Time (s)')
        plt.yscale('log')
        # plt.title('CPU Time vs. Optimized CGPD')
        plt.title(f'CPU Time vs. Optimized CGPD using {integrator_name} integrator.\nLR: {learning_rate}, #iter: {max_iterations}, Gr tol: {grad_tolerance}, CGPD tol: {CGPD_tolerance} m')
        plt.grid()
        title = (f'plots/5/AEX_cpu_time_vs_cgpd_{integrator_name}_{max_iterations}_{learning_rate}.png')
        plt.savefig(title)
        print(f"aex5: Saved plot as {title}")
        plt.close()

    def compute_cgpd(self, iterated_positions):
        """
        Compute the Cumulative Global Position Difference (CGPD) between iterated and SGP4 orbits.

        :param iterated_positions: Array of iterated orbit positions.
        :return: CGPD value in meters.
        """
        # Both orbits start at the same time, so compare only the steps they share
        min_length = min(len(iterated_positions), len(self.sgp4_positions))
        position_differences = iterated_positions[:min_length] - self.sgp4_positions[:min_length]
        # position_differences = iterated_positions - self.sgp4_positions
        magnitudes = np.linalg.norm(position_differences, axis=1)
        cgpd = np.sqrt(np.mean(magnitudes ** 2))
        return cgpd

    def objective_function(self, delta_state):
        """
        Objective function that computes the CGPD given a perturbation to the initial state vector.

        :param delta_state: Perturbation to the initial state vector.
        :return: CGPD value in meters.
        """
        perturbed_initial_state = self.initial_state + delta_state
        start_time = time.time()
        if self.integration_function == self.new_euler_integrator:
            # print('Integrating with Euler') # debug
            iterated_positions, iterated_velocities, iterated_times, _, _ = self.new_euler_integrator(
                perturbed_initial_state, self.step_size, self.stop_time, 
                lambda state: disturbances.total_acceleration_j2(state[:3])  # Pass only the position
            )
        elif self.integration_function == self.rk4_integrator:
            # print('Integrating with RK4') # debug
            iterated_positions, iterated_velocities, iterated_times, _, _ = self.rk4_integrator(
                perturbed_initial_state, self.step_size, self.stop_time, 
                lambda state: disturbances.total_acceleration_j2(state[:3])  # Pass only the position
            )    
        else:
            print('Select an appropriate integrator')

        # # Ensure the integrator includes the initial state
        # if iterated_times[0] != 0:
        #     iterated_positions = np.vstack([self.initial_state[:3], iterated_positions])
        #     iterated_times = np.insert(iterated_times, 0, 0)

        # execution_time = time.time() - start_time
        # print(f"Orbit integration time: {execution_time:.6f} seconds")
        
        return self.compute_cgpd(iterated_positions)

    def gradient_descent(self, learning_rate=1e-4, max_iterations=1000, grad_tolerance=1e-5, CGPD_tolerance=3000):
        """
        Optimize the initial state vector using gradient descent.

        :param learning_rate: Initial step size. It is halved whenever a step would increase the CGPD.
        :param max_iterations: Maximum number of iterations.
        :param grad_tolerance: Convergence tolerance for the gradient norm.
        :param CGPD_tolerance: Convergence tolerance for the CGPD.
        :return: Optimized initial state vector and CGPD.
        """
        start_time_total = time.time()
        print(f"Starting gradient descent optimization with {self.integration_function} integrator LR: {learning_rate}, #iter: {max_iterations}, Gr tol:{grad_tolerance}, CGPD tol: {CGPD_tolerance} m")
        delta_state = np.zeros_like(self.initial_state)
        cgpd_history = []  # Store CGPD for convergence plot
        cgpd_history.append(self.objective_function(np.zeros(6))) # adding starting CGPD

        for iteration in range(max_iterations):
            # print(f"Iteration {iteration + 1}/{max_iterations}...")
            # Compute numerical gradient
            gradient = np.zeros_like(delta_state)
            # 1 m for positions. Much smaller steps get lost in the rounding of positions of ~1e7 m
            epsilon = 1.0
            # Velocities are scaled so that a unit step moves the orbit about as much as 1 m of position
            scale = np.array([1, 1, 1, 1/7.7e3, 1/7.7e3, 1/7.7e3])

            for i in range(len(delta_state)):
                delta = np.zeros_like(delta_state)
                delta[i] = epsilon * scale[i]

                loss_plus = self.objective_function(delta_state + delta)
                loss_minus = self.objective_function(delta_state - delta)

                gradient[i] = (loss_plus - loss_minus) / (2 * epsilon)

            # Update the state vector. If the CGPD would increase, halve the learning rate and try again
            for _ in range(30):
                new_delta_state = delta_state - learning_rate * gradient * scale
                current_cgpd = self.objective_function(new_delta_state)
                if current_cgpd < cgpd_history[-1]:
                    break
                learning_rate /= 2
            else:
                print(f"No further improvement after {iteration} iterations (CGPD: {cgpd_history[-1]:.6f}).")
                break
            delta_state = new_delta_state

            # Store the CGPD for plotting
            cgpd_history.append(current_cgpd)
            
            # Check for convergence
            grad_norm = np.linalg.norm(gradient)

            print(f"Iteration {iteration + 1}/{max_iterations}, Gradient Norm: {grad_norm:.6f}, CGPD: {current_cgpd:.6f}")

            if grad_norm < grad_tolerance:
                print(f"Converged in {iteration + 1} iterations with gradient norm {grad_norm:.6f} (CGPD is {current_cgpd:.6f}).")
                break
            elif current_cgpd < CGPD_tolerance:
                print(f"Converged in {iteration + 1} iterations with CGPD: {current_cgpd:.6f} (Gradient norm is {grad_norm:.6f}).")
                break

        # Compute optimized CGPD
        optimized_cgpd = self.objective_function(delta_state)
        optimized_state = self.initial_state + delta_state

        total_cpu_time = time.time() - start_time_total
        avg_iteration_time = total_cpu_time / len(cgpd_history) if cgpd_history else 0

        print(f"Total CPU Time for Optimization: {total_cpu_time:.6f} seconds")
        print(f"Average Time per Iteration: {avg_iteration_time:.6f} seconds")

        return optimized_state, optimized_cgpd, cgpd_history, total_cpu_time, avg_iteration_time

    def plot_convergence(self, cgpd_history, learning_rate, max_iterations, grad_tolerance, CGPD_tolerance, step_size):
        """
        Plot the convergence of the optimization.

        :param cgpd_history: List of CGPD values per iteration.
        """
        # This is just for the filename
        if self.integration_function == self.rk4_integrator:
            integrator_name = 'RK4'
        elif self.integration_function == self.new_euler_integrator:
            integrator_name = 'Euler'
        else:
            integrator_name = 'WrongIntegrator'
        plt.figure()
        plt.plot(cgpd_history, marker='o', linestyle='-')
        plt.xlabel('Iteration')
        plt.ylabel('CGPD (m)')
        plt.title(f'Int: {integrator_name}, TS: {step_size}s, LR: {learning_rate}, #iter: {max_iterations}, Gr tol:{grad_tolerance}, CGPD tol: {CGPD_tolerance} m')
        plt.grid(True)
        title = (f'plots/5/convergence_plot_{integrator_name}_{max_iterations}_{learning_rate}.png')
        plt.savefig(title)
        print(f"base5: Saved convergence plot as {title}")
        plt.close()

    def plot_orbit_coordinates(self, integrated_positions, optimized_positions, integrated_velocities, optimized_velocities, learning_rate, max_iterations, grad_tolerance, CGPD_tolerance, step_size):
        """
        Plot the SGP4, integrated, and optimized orbits by coordinates.
        :param integrated_positions: Integrated orbit positions.
        :param optimized_positions: Optimized orbit positions.
        :param integrated_velocities: Integrated orbit velocities.
        :param optimized_velocities: Optimized orbit velocities.
        """
        times = self.sgp4_times
        times_seconds = (times - times[0]) * 86400

        # This is just for the filename
        if self.integration_function == self.rk4_integrator:
            integrator_name = 'RK4'
        elif self.integration_function == self.new_euler_integrator:
            integrator_name = 'Euler'
        else:
            integrator_name = 'WrongIntegrator'

        fig, axs = plt.subplots(3, 2, figsize=(15, 12), sharex=True)
        labels = ['X', 'Y', 'Z']
        for i in range(3):
            # Position subplots (left column)
            axs[i, 0].plot(times_seconds, self.sgp4_positions[:, i], label='SGP4', linestyle='-')
            axs[i, 0].plot(times_seconds, integrated_positions[:, i], label='Integrated', linestyle='--')
            axs[i, 0].plot(times_seconds, optimized_positions[:, i], label='Optimized', linestyle='-.')

            # Add differences to the second y-axis
            ax2 = axs[i, 0].twinx()
            ax2.plot(times_seconds, integrated_positions[:, i] - self.sgp4_positions[:, i], label='Integrated - SGP4', linestyle=':', color='orange')
            ax2.plot(times_seconds, optimized_positions[:, i] - self.sgp4_positions[:, i], label='Optimized - SGP4', linestyle=':', color='purple')
            ax2.set_ylabel('Difference (m)')

            axs[i, 0].set_ylabel(f'Position {labels[i]} (m)')
            axs[i, 0].legend(loc='upper left')
            ax2.legend(loc='upper right')
            axs[i, 0].grid()

            # Velocity subplots (right column)
            axs[i, 1].plot(times_seconds, self.sgp4_velocities[:, i], label='SGP4', linestyle='-')
            axs[i, 1].plot(times_seconds, integrated_velocities[:, i], label='Integrated', linestyle='--')
            axs[i, 1].plot(times_seconds, optimized_velocities[:, i], label='Optimized', linestyle='-.')

            # Add differences to the second y-axis
            ax2 = axs[i, 1].twinx()
            ax2.plot(times_seconds, integrated_velocities[:, i] - self.sgp4_velocities[:, i], label='Integrated - SGP4', linestyle=':', color='orange')
            ax2.plot(times_seconds, optimized_velocities[:, i] - self.sgp4_velocities[:, i], label='Optimized - SGP4', linestyle=':', color='purple')
            ax2.set_ylabel('Difference (m/s)')

            axs[i, 1].set_ylabel(f'Velocity {labels[i]} (m/s)')
            axs[i, 1].legend(loc='upper left')
            ax2.legend(loc='upper right')
            axs[i, 1].grid()

        axs[2, 0].set_xlabel('Time (s)')
        axs[2, 1].set_xlabel('Time (s)')

        # Format the time axis
        for ax in axs.flat:  # Use .flat to iterate over all Axes in the 2D array
            ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
            ax.xaxis.get_major_formatter().set_scientific(False)
            ax.xaxis.get_major_formatter().set_useOffset(False)


        plt.tight_layout(rect=[0, 0, 1, 0.96])  # Adjust layout to make room for the title
        fig.suptitle(f'Int: {integrator_name}, TS: {step_size}s, LR: {learning_rate}, #iter: {max_iterations}, Gr tol: {grad_tolerance}, CGPD tol: {CGPD_tolerance} m')
        title = (f'plots/5/coordinate_plot_{integrator_name}_{max_iterations}_{learning_rate}.png')
        plt.savefig(title)
        print(f"Base5: Saved coordinate plot as {title}")
        plt.close()

    def plot_orbit_magnitudes(self, integrated_positions, optimized_positions, integrated_velocities, optimized_velocities, learning_rate, max_iterations, grad_tolerance, CGPD_tolerance, step_size):
        """
        Plot the magnitudes of SGP4, integrated, and optimized orbits.
        :param integrated_positions: Integrated orbit positions.
        :param optimized_positions: Optimized orbit positions.
        :param integrated_velocities: Integrated orbit velocities.
        :param optimized_velocities: Optimized orbit velocities.
        """
        times = self.sgp4_times
        times_seconds = (times - times[0]) * 86400

        # This is just for the filename
        if self.integration_function == self.rk4_integrator:
            integrator_name = 'RK4'
        elif self.integration_function == self.new_euler_integrator:
            integrator_name = 'Euler'
        else:
            integrator_name = 'WrongIntegrator'

        sgp4_position_magnitudes = np.linalg.norm(self.sgp4_positions, axis=1)
        integrated_position_magnitudes = np.linalg.norm(integrated_positions, axis=1)
        optimized_position_magnitudes = np.linalg.norm(optimized_positions, axis=1)

        sgp4_velocity_magnitudes = np.linalg.norm(self.sgp4_velocities, axis=1)
        integrated_velocity_magnitudes = np.linalg.norm(integrated_velocities, axis=1)
        optimized_velocity_magnitudes = np.linalg.norm(optimized_velocities, axis=1)

        # Compute magnitude differences as the magnitudes of the difference vectors
        integrated_position_diff_magnitudes = np.linalg.norm(integrated_positions - self.sgp4_positions, axis=1)
        optimized_position_diff_magnitudes = np.linalg.norm(optimized_positions - self.sgp4_positions, axis=1)

        integrated_velocity_diff_magnitudes = np.linalg.norm(integrated_velocities - self.sgp4_velocities, axis=1)
        optimized_velocity_diff_magnitudes = np.linalg.norm(optimized_velocities - self.sgp4_velocities, axis=1)

        fig, axs = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

        # Position magnitudes
        ax1 = axs[0]
        ax1.plot(times_seconds, sgp4_position_magnitudes, label='SGP4')
        ax1.plot(times_seconds, integrated_position_magnitudes, label='Integrated')
        ax1.plot(times_seconds, optimized_position_magnitudes, label='Optimized')
        ax1.set_ylabel('Position Magnitude (m)')
        ax1.grid()

        ax2 = ax1.twinx()
        ax2.plot(times_seconds, integrated_position_diff_magnitudes, label='Integrated - SGP4', linestyle=':', color='orange')
        ax2.plot(times_seconds, optimized_position_diff_magnitudes, label='Optimized - SGP4', linestyle=':', color='purple')
        ax2.set_ylabel('Difference (m)')

        ax1.legend(loc='upper left')
        ax2.legend(loc='upper right')

        # Velocity magnitudes
        ax3 = axs[1]
        ax3.plot(times_seconds, sgp4_velocity_magnitudes, label='SGP4')
        ax3.plot(times_seconds, integrated_velocity_magnitudes, label='Integrated')
        ax3.plot(times_seconds, optimized_velocity_magnitudes, label='Optimized')
        ax3.set_ylabel('Velocity Magnitude (m/s)')
        ax3.set_xlabel('Time (s)')
        ax3.grid()

        ax4 = ax3.twinx()
        ax4.plot(times_seconds, integrated_velocity_diff_magnitudes, label='Integrated - SGP4', linestyle=':', color='orange')
        ax4.plot(times_seconds, optimized_velocity_diff_magnitudes, label='Optimized - SGP4', linestyle=':', color='purple')
        ax4.set_ylabel('Difference (m/s)')

        ax3.legend(loc='upper left')
        ax4.legend(loc='upper right')

        # Format the time axis
        for ax in axs:
            ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
            ax.xaxis.get_major_formatter().set_scientific(False)
            ax.xaxis.get_major_formatter().set_useOffset(False)

        plt.tight_layout(rect=[0, 0, 1, 0.96])  # Adjust layout to make room for the title
        fig.suptitle(f'Int: {integrator_name}, TS: {step_size}s, LR: {learning_rate}, #iter: {max_iterations}, Gr tol: {grad_tolerance}, CGPD tol: {CGPD_tolerance} m')
        title = (f'plots/5/magnitude_plot_{integrator_name}_{max_iterations}_{learning_rate}.png')
        plt.savefig(title)
        print(f"Base5: Saved magnitude plot as {title}")
        plt.close()


if __name__ == "__main__":
    # First state of the SGP4 orbit
    sgp4_state = np.array([-269144.58750509, 22928582.27670226, -18666902.61861848, -2666.87542421, -1600.58964767, -1942.64588973])
    # Start from a deliberately wrong state (about 700 m and 0.07 m/s away), to see how well the fit recovers
    initial_error = np.array([500, -300, 400, 0.05, -0.03, 0.04])
    initial_state = sgp4_state + initial_error
    print("Initial State:", initial_state)
    step_size = 60

    max_iterations = 200 # Custom maximum iterations
    grad_tolerance = 1e-5  # Custom tolerance
    CGPD_tolerance = 100 # in m tolerance for CGPD

    learning_rates_list = [100] # Initial learning rate, halved when a step would increase the CGPD

    for learning_rate in learning_rates_list:
        # Instantiate the optimizer
        optimizer = OrbitOptimizer(
            satellite, start_time_datetime, end_time_datetime, None, initial_state, step_size
        )

        ## SELECT AN INTEGRATOR
        # optimizer.integration_function = optimizer.new_euler_integrator
        optimizer.integration_function = optimizer.rk4_integrator

        # Report the CGPD that your cost function returns when delta=0 in meters.
        print("sf_REG_CGPDInt_NUM_1 =", optimizer.objective_function(np.zeros(6)))

        optimized_state, optimized_cgpd, cgpd_history, total_cpu_time, avg_iteration_time  = optimizer.gradient_descent(learning_rate=learning_rate, max_iterations=max_iterations, grad_tolerance=grad_tolerance, CGPD_tolerance=CGPD_tolerance)

        print("Optimized State:", optimized_state)
        print("Optimized CGPD:", optimized_cgpd)

        # Integrate the initial state to get the integrated orbit
        integrated_positions, integrated_velocities, _, _, _ = optimizer.integration_function(
            optimizer.initial_state, optimizer.step_size, optimizer.stop_time,
            lambda state: disturbances.total_acceleration_j2(state[:3])  # Example acceleration function
        )

        # Integrate the optimized state to get the optimized orbit
        optimized_positions, optimized_velocities, _, _, _ = optimizer.integration_function(
            optimized_state, optimizer.step_size, optimizer.stop_time,
            lambda state: disturbances.total_acceleration_j2(state[:3])  # Example acceleration function
        )

        # Plot the results
        optimizer.plot_orbit_coordinates(integrated_positions, optimized_positions, integrated_velocities, optimized_velocities, learning_rate, max_iterations, grad_tolerance, CGPD_tolerance, step_size)
        optimizer.plot_orbit_magnitudes(integrated_positions, optimized_positions, integrated_velocities, optimized_velocities, learning_rate, max_iterations, grad_tolerance, CGPD_tolerance, step_size)
        optimizer.plot_convergence(cgpd_history, learning_rate, max_iterations, grad_tolerance, CGPD_tolerance, step_size)