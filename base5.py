import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import sys
import os
from datetime import datetime, timezone
from sgp4.conveniences import sat_epoch_datetime
import time
# Add the parent directory of the other assignments to sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)

from a2.base import orbiter
from a4.base4 import disturbances

'''
Assignment A5
Objectives:
This assignment intends to challenge you to improve your orbit prediction by optimizing the initial state vector, using one of the optimization algorithms discussed in the lecture, so that you get a better orbit fit to the SGP4 orbit. If you wish to use any other optimization algorithm, please say so in Brightspace and state the reasons for your choice. In any case, the algorithm has to be fully developed by you.

Use of libraries:
You must not use any library that performs any kind of optimization or estimation. 

Special considerations for this assignment:
This assignment will require that you perform **numerous orbit integrations**. The speed with which you can do this is crucial. With this in mind, choose the parameters that define the time domain, i.e., start, step and stop times, such that each orbit integration:
  - considers the same `tf` between 0.1 to 2 orbital periods from `ti`,
  - considers the same `dt` that leads to a time domain with length equal to at least 1e4 for the Euler integrator or 5e2 for RK4 (or other) integrators, 
  - does not take longer than half a second of [wall-clock time](https://pythonspeed.com/articles/blocking-cpu-or-io/), with smaller execution times preferable, and
  - produces an integrated orbit with a cumulative global position difference (CGPD) relative to the SGP4 orbit that is larger than 1 km.
These requirements supersede those specified in the rules.

As suggested in the requirements above, **you are free to make the step/stop time as small as possible**, even less than one orbital revolution. Even if that's OK, try to complete one orbit revolution. This is needed in order to avoid that the search space of the optimization is too flat, i.e., you have something substantial to optimize. As an extreme example you should avoid, if you choose stop time of 1 second (assuming start time of zero) and an integration time step of 0.05 s (which puts you within the requirements above), your orbit will move roughly 7 km, and your 3D position difference will be on the order of centimetres. This will make your analysis unnecessarily difficult.

If you are not able to make the 0.5 seconds benchmark, there may be **unnecessary code in the integration kernel**, i.e., the part of the code that computes $`y_{i+1}`$. Unnecessary code are `if`, `print` and other non-mathematical statements. Avoid saving your new states by appending a onto growing matrix (using `np.append` or `np.column_stack`) but find a way to directly assign to a pre-sized matrix (possibly there are others techniques). Also critically assess which perturbations make sense to include, refer to the last assignment where you quantified their magnitude and effect on the orbit. There is no bonus points for using all or most perturbations, and you are essentially wasting your time, reducing the time domain unnecessarily and overall undermining the objective of this assignment. Spend some time streamlining your integration function, it will pay back later.

So that you have an idea of the **number of orbit integrations** you will be doing, let's take the example of a grid search optimization. With 3 values (which is not a lot) for each one of the 6 unknowns (3 positions and 3 velocities), your search space has a size of 3^6=729 and each optimization run will take roughly 6 minutes (assuming half a second per orbit integration). If you build your grid with 5 values for each unknown, your optimization may take over two hours to finish. It is not a bad idea to adapt the values of the grid manually after each optimization run, or implement a more advanced optimization algorithm.

If you are using the **Euler integrator**, make sure your orbit is not "spiralling outwards" and reduce the step size and end times to avoid this.

You have the option to use **any perturbations** in your orbit integration, or none. Any additional orbit perturbation will slow down your orbit integrations. However, the more perturbations you add, the closer your force model is to SGP4's, and you will be able to get a much lower orbit difference. Try experimenting with different perturbations to find the best balance between speed and accuracy.

You will be asked to compute the CGPD. Recall that the global position difference Upsilon_i^0(pos) is the epoch-wise (subscript "i") magnitude of the position difference vector (superscript "pos"). Please use the RMS over time of these quantities to compute the CGPD $Upsilon^(RMS,pos), as was done for assignment A3.

You will have to compare three orbits: SGP4, integrated and optimized orbits. Make sure **the time domain is common** to all three orbits when you make the comparisons in task [Plot the SGP4, integrated and optimized orbits](#plot-the-sgp4-integrated-and-optimized-orbits) and [Assignment excellence](#assignment-excellence).
'''

# Read TLEs
tle_file = "a5/tle.txt"  # Replace with the path to TLE file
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
        num_steps = int(stop_time / time_step)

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
            num_steps = int(stop_time / time_step)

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
            optimized_state, optimized_cgpd, _, _, _ = self.gradient_descent(
                learning_rate=learning_rate, max_iterations=max_iterations, grad_tolerance=grad_tolerance, CGPD_tolerance=CGPD_tolerance
            )
            total_cpu_time = time.time() - start_time

            total_cpu_times.append(total_cpu_time)
            avg_iteration_times.append(total_cpu_time / len(self.sgp4_times))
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
        title = (f'a5/plots/aex/AEX_step_vs_cpu_time_{integrator_name}_{max_iterations}_{learning_rate}.png')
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
        title = (f'a5/plots/aex/AEX_step_vs_cgpd_{integrator_name}_{max_iterations}_{learning_rate}.png')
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
        title = (f'a5/plots/aex/AEX_cpu_time_vs_cgpd_{integrator_name}_{max_iterations}_{learning_rate}.png')
        plt.savefig(title)
        print(f"aex5: Saved plot as {title}")
        plt.close()

    def compute_cgpd(self, iterated_positions):
        """
        Compute the Cumulative Global Position Difference (CGPD) between iterated and SGP4 orbits.

        :param iterated_positions: Array of iterated orbit positions.
        :return: CGPD value in meters.
        """
        # This is an ugly fix needed for AEX with time step at 70 don't ask why it works for 10, 20, 30, 50.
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

    def gradient_descent(self, learning_rate=1e-4, max_iterations=1000, grad_tolerance=-5, CGPD_tolerance=3000):
        """
        Optimize the initial state vector using gradient descent.

        :param learning_rate: Step size for the gradient descent algorithm.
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
            epsilon = 1e-8

            for i in range(len(delta_state)):
                delta = np.zeros_like(delta_state)
                if i < 3:  # For position components
                    delta[i] = epsilon
                else:  # For velocity components, this was causing huge issues. The ratio is the magnitude ratio
                    delta[i] = epsilon / 7.7e3

                loss_plus = self.objective_function(delta_state + delta)
                loss_minus = self.objective_function(delta_state - delta)

                gradient[i] = (loss_plus - loss_minus) / (2 * epsilon)

            # Update the state vector
            delta_state -= learning_rate * gradient

            # Store the CGPD for plotting
            current_cgpd = self.objective_function(delta_state)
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
        if optimizer.integration_function == optimizer.rk4_integrator:
            integrator_name = 'RK4'
        elif optimizer.integration_function == optimizer.new_euler_integrator:
            integrator_name = 'Euler'
        else:
            integrator_name = 'WrongIntegrator'
        plt.figure()
        plt.plot(cgpd_history, marker='o', linestyle='-')
        plt.xlabel('Iteration')
        plt.ylabel('CGPD (m)')
        plt.title(f'Int: {integrator_name}, TS: {step_size}s, LR: {learning_rate}, #iter: {max_iterations}, Gr tol:{grad_tolerance}, CGPD tol: {CGPD_tolerance} m')
        plt.grid(True)
        title = (f'a5/plots/convergence_plot_{integrator_name}_{max_iterations}_{learning_rate}.png')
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
        if optimizer.integration_function == optimizer.rk4_integrator:
            integrator_name = 'RK4'
        elif optimizer.integration_function == optimizer.new_euler_integrator:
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
        title = (f'a5/plots/coordinate_plot_{integrator_name}_{max_iterations}_{learning_rate}.png')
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
        if optimizer.integration_function == optimizer.rk4_integrator:
            integrator_name = 'RK4'
        elif optimizer.integration_function == optimizer.new_euler_integrator:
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
        title = (f'a5/plots/magnitude_plot_{integrator_name}_{max_iterations}_{learning_rate}.png')
        plt.savefig(title)
        print(f"Base5: Saved magnitude plot as {title}")
        plt.close()


if __name__ == "__main__":
    initial_state = np.array([-269144.58750509, 22928582.27670226, -18666902.61861848, -2666.87542421, -1600.58964767, -1942.64588973])  # Initial state of SGP4
    # initial_state = np.array([-2.69145621e+05,  2.29285817e+07, -1.86669037e+07, -2.66681946e+03, -1.59880431e+03, -1.94406773e+03]) # 1km CGPD
    # initial_state = np.array([-2.69145569e+05, 2.29285818e+07, -1.86669036e+07, -2.66683223e+03, -1.59911318e+03, -1.94387640e+03]) # 5km CGPD
    print("Initial State:", initial_state)
    step_size = 10
    stop_time = stop_time

    # learning_rate = 1e-4      # Custom learning rate
    max_iterations = 10 # Custom maximum iterations
    grad_tolerance = 1e-5  # Custom tolerance
    CGPD_tolerance = 2000 # in m tolerance for CGPD

    # learning_rates_list = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    # learning_rates_list = [1e-4, 1e-3, 1e-2]
    learning_rates_list = [1e-3] # Faster

    for learning_rate in learning_rates_list:
        # Instantiate the optimizer
        optimizer = OrbitOptimizer(
            satellite, start_time_datetime, end_time_datetime, None, initial_state, step_size
        )

        ## SELECT AN INTEGRATOR
        # optimizer.integration_function = optimizer.new_euler_integrator # Euler starts from 42k of CGPD and takes many iterations, but is fast
        optimizer.integration_function = optimizer.rk4_integrator # RK4 starts from 10k of CGPD and converges in few iterations (2)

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