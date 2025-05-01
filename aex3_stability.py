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
from a2.base import orbiter, TimeConversion, CoordinateConversion
print('loaded a2.base orbiter')
print('loading a3 stuff')
from base3 import propagator, satellite, start_time_datetime, end_time_datetime
print('loaded a3 stuff')

step = 10  # Time step input (seconds)

#################################################
####### ASSIGNMENT EXCELLENCE (STABILITY) #######
#################################################

def run_delta_sweep(
    euler_positions_nominal, 
    euler_velocities_nominal, 
    euler_times_nominal,
    propagator, 
    step, 
    stop_time, 
    max_deltas,
    output_prefix="a3/plots"
):
    """
    Runs a sweep of different delta values for each state component, computes CGPD,
    and produces two plots: one for position components, one for velocity components.

    Args:
        euler_positions_nominal (np.ndarray): Nominal orbit positions (N x 3) from Euler integrator, in meters.
        euler_velocities_nominal (np.ndarray): Nominal orbit velocities (N x 3) from Euler integrator, in m/s.
        euler_times_nominal (np.ndarray): Times (N) for the nominal orbit, in seconds (or whatever your code uses).
        propagator (object): Your `propagator` class with the `euler_integrator` method.
        step (float): Time step for integration (seconds).
        stop_time (float): Total simulation time in seconds.
        max_deltas (dict): Dictionary of max deltas for each state component, e.g.,
                           {'delta_x': 3e3, 'delta_y': 1.3e2, 'delta_z': 1.6e2,
                            'delta_vx': 1.6e-2, 'delta_vy': 2.4e-2, 'delta_vz': 2e-2}.
        output_prefix (str): Where to save output plots.
    """

    # Step 1: Identify the 6 keys
    keys_position = ['delta_x', 'delta_y', 'delta_z']
    keys_velocity = ['delta_vx', 'delta_vy', 'delta_vz']
    all_keys = keys_position + keys_velocity

    # Step 2: For each key, define logspaced deltas
    # We'll store these arrays in a dictionary for quick reference
    num_deltas = 10  # or more
    delta_sweep = {}
    for k in all_keys:
        # e.g. logspace from, say, 1e-6 * max_delta up to max_delta
        max_val = max_deltas[k]
        min_val = max_val * 1e-6  # define "very small"
        delta_sweep[k] = np.logspace(np.log10(min_val), np.log10(max_val), num=num_deltas)

    # Step 3: For each key, for each delta, compute the CGPD
    # We'll store CGPD results in a dictionary of arrays
    cgpd_results = {k: [] for k in all_keys}  # each key -> list of CGPD values

    # The nominal initial state for the orbits:
    #   i.e. from your 'nominal orbit' at time index 0
    nominal_x0 = euler_positions_nominal[0]
    nominal_v0 = euler_velocities_nominal[0]

    # The time array for the nominal orbit
    # Make sure we consistently compare out to the same # of steps
    min_length = len(euler_positions_nominal)
    times_nominal = euler_times_nominal[:min_length]

    # A small function to compute RMS over time (the CGPD)
    def compute_cgpd(positions1, positions2):
        """Return RMS of L2-norm difference over time."""
        n = min(len(positions1), len(positions2))
        diff = positions1[:n] - positions2[:n]  # shape (n, 3)
        diff_norms = np.linalg.norm(diff, axis=1)  # (n,)
        return np.sqrt(np.mean(diff_norms**2))

    # For each state component (6 total)
    for k in all_keys:
        # array of deltas: delta_sweep[k]
        for delta_val in delta_sweep[k]:
            # Build the initial state for this delta
            delta_state = [
                nominal_x0[0],  # same x as nominal
                nominal_x0[1],  # same y
                nominal_x0[2],  # same z
                nominal_v0[0],  # same vx
                nominal_v0[1],  # same vy
                nominal_v0[2],  # same vz
            ]

            # Apply the delta
            if k == 'delta_x':
                delta_state[0] += delta_val
            elif k == 'delta_y':
                delta_state[1] += delta_val
            elif k == 'delta_z':
                delta_state[2] += delta_val
            elif k == 'delta_vx':
                delta_state[3] += delta_val
            elif k == 'delta_vy':
                delta_state[4] += delta_val
            elif k == 'delta_vz':
                delta_state[5] += delta_val

            # Integrate with Euler
            delta_positions, delta_velocities, _, _, _ = propagator.euler_integrator(
                delta_state,
                step,
                stop_time,
                propagator.gravitational_acceleration
            )

            # Compute CGPD relative to nominal
            cgpd_val = compute_cgpd(delta_positions, euler_positions_nominal)
            cgpd_results[k].append(cgpd_val)

    # Step 4: Plot results
    # 2 plots needed:
    #   1) "Position components" (delta_x, delta_y, delta_z)
    #   2) "Velocity components" (delta_vx, delta_vy, delta_vz)

    # For convenience retrieve the x-values for the plot from delta_sweep
    plt.figure(figsize=(10, 6))
    for k in keys_position:
        plt.plot(
            delta_sweep[k],
            cgpd_results[k],
            marker='o',
            label=k
        )
    plt.xscale('log')  # helpful to see how errors scale
    plt.yscale('log')  #
    plt.xlabel("Delta (m)")  # for velocity, strictly speaking, it's m/s, but let's keep it simple
    plt.ylabel("CGPD (m)")
    plt.title("CGPD vs. Delta (Position Components)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{output_prefix}/CGPD_vs_delta_position.png", bbox_inches="tight")
    plt.close()

    # Now velocity
    plt.figure(figsize=(10, 6))
    for k in keys_velocity:
        plt.plot(
            delta_sweep[k],
            cgpd_results[k],
            marker='o',
            label=k
        )
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel("Delta (m/s)")
    plt.ylabel("CGPD (m)")
    plt.title("CGPD vs. Delta (Velocity Components)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{output_prefix}/CGPD_vs_delta_velocity.png", bbox_inches="tight")
    plt.close()

if __name__ == "__main__":

    # === 1) NOMINAL ORBIT SETUP AND INTEGRATION ===
    # Define time range for propagation (start, end, and step in seconds)
    print('AEX Stability A3: propagating sgp4')
    sgp4_positions, sgp4_velocities, sgp4_times = orbiter.sgp4_propagator(satellite, start_time_datetime, step, end_time_datetime)
    # Compute total simulation time in seconds
    stop_time = (end_time_datetime - start_time_datetime).total_seconds()
    
    # Initial state [x, y, z, vx, vy, vz] (position in meters, velocity in m/s)
    initial_state_euler = [sgp4_positions[0][0]*1000, sgp4_positions[0][1]*1000, sgp4_positions[0][2]*1000, sgp4_velocities[0][0]*1000, sgp4_velocities[0][1]*1000, sgp4_velocities[0][2]*1000]  # Roughly a low Earth orbit

    # Run the Euler integrator
    print('AEX Stability A3: propagating Euler (nominal)')
    euler_positions_nominal, euler_velocities_nominal, euler_times_nominal, total_cpu_time, avg_time_per_step = propagator.euler_integrator(initial_state_euler, step, stop_time, propagator.gravitational_acceleration)

    # === 2) DEFINE DELTAS FOR THE 6 INITIAL STATE COMPONENTS ===
    delta_values = {
        'delta_x': 3e3,     # meters
        'delta_y': 1.3e2,     # meters
        'delta_z': 1.6e2,     # meters
        'delta_vx': 1.6e-2,   # m/s
        'delta_vy': 2.4e-2,   # m/s
        'delta_vz': 2e-2    # m/s
    }

    # === 3) PROPAGATE DELTA ORBITS ===
    delta_orbits_positions = {}
    delta_orbits_velocities = {}

    for delta_key, delta_val in delta_values.items():
        # Make a copy of nominal initial state
        delta_state = [euler_positions_nominal[0][0], euler_positions_nominal[0][1], euler_positions_nominal[0][2], euler_velocities_nominal[0][0], euler_velocities_nominal[0][1], euler_velocities_nominal[0][2]]
        # print(f'Delta state: {delta_state}')
        # Apply the delta
        if delta_key == 'delta_x':
            delta_state[0] += delta_val
        elif delta_key == 'delta_y':
            delta_state[1] += delta_val
        elif delta_key == 'delta_z':
            delta_state[2] += delta_val
        elif delta_key == 'delta_vx':
            delta_state[3] += delta_val
        elif delta_key == 'delta_vy':
            delta_state[4] += delta_val
        elif delta_key == 'delta_vz':
            delta_state[5] += delta_val

        # Integrate with Euler
        print(f'AEX Stability A3: propagating Euler ({delta_key})')

        euler_positions_delta, euler_velocities_delta, _, _, _ = \
            propagator.euler_integrator(delta_state, step, stop_time,
                                        propagator.gravitational_acceleration)

        # Store results
        delta_orbits_positions[delta_key] = euler_positions_delta
        delta_orbits_velocities[delta_key] = euler_velocities_delta

    # === 4) COMPUTE AND PLOT GPD FOR EACH DELTA ORBIT ===
    # Compare delta orbit positions vs. nominal orbit positions
    min_length = len(euler_positions_nominal)  # assume all have same length
    time_array = euler_times_nominal[:min_length]
    gpd_dict = {}

    plt.figure(figsize=(10, 6))
    for delta_key, euler_positions_delta in delta_orbits_positions.items():
        # Truncate if necessary
        min_len_local = min(min_length, len(euler_positions_delta))
        pos_nom_trunc = euler_positions_nominal[:min_len_local]
        pos_delta_trunc = euler_positions_delta[:min_len_local]
        times_trunc = time_array[:min_len_local]

        # Compute GPD
        diff = pos_delta_trunc - pos_nom_trunc
        gpd = np.linalg.norm(diff, axis=1)

        # Check maximum deviation (warn if exceeds 10 km)
        max_diff = np.max(gpd)
        if max_diff > 10_000:  # 10 km in meters
            print(f"WARNING: Orbit with {delta_key} exceeds 10 km at some point (max diff = {max_diff:.2f} m)")

        print(f'AEX Stability A3: plotting ({delta_key})')
        # Plot GPD vs time
        # Retrieve the actual delta from your `delta_values` dictionary
        current_delta = delta_values[delta_key]

        # Build a legend string that includes the key and the delta value
        # Example label: "delta_x (1.0 m)" or "delta_vy (0.001 m/s)".
        # You can refine the units if desired; for example, if it's a velocity, add "m/s" to the label.
        if 'v' in delta_key:
            legend_label = f"{delta_key} = {current_delta} m/s"
        else:
            legend_label = f"{delta_key} = {current_delta} m"

        # Plot
        plt.plot(times_trunc, gpd, label=legend_label)

    plt.title("GPD vs Time for Each Delta in the Initial State (Euler)")
    plt.xlabel("Time (s)")
    plt.ylabel("GPD (m)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("a3/plots/AEX_stability_GPD_delta_orbits.png", bbox_inches="tight")
    plt.close()
    # print('AEX Stability A3: FINISHED')

    ####################################################################
    # Orbit sensitivity to small changes in the initial state vector ###
    ####################################################################
    max_deltas = {
        'delta_x': 3e3,      # meters
        'delta_y': 1.3e2,    # meters
        'delta_z': 1.6e2,    # meters
        'delta_vx': 1.6e-2,  # m/s
        'delta_vy': 2.4e-2,  # m/s
        'delta_vz': 2e-2     # m/s
    }

    run_delta_sweep(
        euler_positions_nominal=euler_positions_nominal,
        euler_velocities_nominal=euler_velocities_nominal,
        euler_times_nominal=euler_times_nominal,
        propagator=propagator,
        step=step,
        stop_time=stop_time,
        max_deltas=max_deltas,
        output_prefix="a3/plots"
    )
    print("Finished running delta sweep.")

    # === ADDITIONAL PLOT ===
    min_length = len(euler_positions_nominal)
    time_array = euler_times_nominal[:min_length]
    gpd_dict = {}

    # First, we plot only the GPD on the main y-axis
    plt.figure(figsize=(10, 6))
    ax = plt.gca()  # Primary axis for GPD

    # Plot GPD lines
    gpd_lines = []
    gpd_labels = []
    for delta_key, euler_positions_delta in delta_orbits_positions.items():
        # Truncate if necessary
        min_len_local = min(min_length, len(euler_positions_delta))
        pos_nom_trunc = euler_positions_nominal[:min_len_local]
        pos_delta_trunc = euler_positions_delta[:min_len_local]
        times_trunc = time_array[:min_len_local]

        # Compute GPD
        diff = pos_delta_trunc - pos_nom_trunc
        gpd = np.linalg.norm(diff, axis=1)

        # Check maximum deviation (warn if exceeds 10 km)
        max_diff = np.max(gpd)
        if max_diff > 10_000:  # 10 km in meters
            print(f"WARNING: Orbit with {delta_key} exceeds 10 km (max diff = {max_diff:.2f} m)")

        current_delta = delta_values[delta_key]
        if 'v' in delta_key:
            legend_label = f"{delta_key} = {current_delta} m/s"
        else:
            legend_label = f"{delta_key} = {current_delta} m"

        line = ax.plot(times_trunc, gpd, label=legend_label)
        gpd_lines.append(line[0])        # store line for legend
        gpd_labels.append(legend_label)  # store label for legend

    ax.set_title("GPD vs Time + Nominal XYZ on Second Axis")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("GPD (m)")
    ax.grid(True)

    # Now create a second y-axis for the nominal position data
    ax2 = ax.twinx()  # Secondary axis for nominal positions

    # Plot nominal X, Y, Z in dotted style
    pos_lines = []
    pos_labels = []
    line_x = ax2.plot(
        time_array, euler_positions_nominal[:min_length, 0],
        '--', color='gray', label='Nominal X (m)'
    )
    line_y = ax2.plot(
        time_array, euler_positions_nominal[:min_length, 1],
        '--', color='orange', label='Nominal Y (m)'
    )
    line_z = ax2.plot(
        time_array, euler_positions_nominal[:min_length, 2],
        '--', color='green', label='Nominal Z (m)'
    )

    pos_lines.extend([line_x[0], line_y[0], line_z[0]])
    pos_labels.extend(["Nominal X (m)", "Nominal Y (m)", "Nominal Z (m)"])
    ax2.set_ylabel("Nominal Position (m)")

    # Compute the orbital radius from Earth’s center
    nominal_radius = np.linalg.norm(euler_positions_nominal[:min_length, :], axis=1)
    line_r = ax2.plot(
        time_array, nominal_radius,
        '--', color='blue', label='Nominal Radius (m)'
    )
    pos_lines.append(line_r[0])
    pos_labels.append("Nominal Radius (m)")

    ax2.set_ylabel("Position (m) / Radius (m)")

    # Combine legends from both axes
    lines_combined = gpd_lines + pos_lines
    labels_combined = gpd_labels + pos_labels
    ax.legend(lines_combined, labels_combined, loc="best")

    plt.tight_layout()
    plt.savefig("a3/plots/AEX_stability_GPD_plus_nominal_xyz_radius_2yaxes.png", bbox_inches="tight")
    plt.close()

    print("AEX Stability A3: FINISHED (GPD + nominal X, Y, Z, Radius)")    

    # === ADDITIONAL PLOT ===
    min_length = len(euler_positions_nominal)
    time_array = euler_times_nominal[:min_length]

    # Create the figure
    plt.figure(figsize=(10, 6))
    ax = plt.gca()  # Primary axis for GPD

    gpd_lines = []
    gpd_labels = []

    # 1) Plot GPD lines for ALL delta orbits
    for delta_key, euler_positions_delta in delta_orbits_positions.items():
        # Truncate if necessary
        min_len_local = min(min_length, len(euler_positions_delta))
        pos_nom_trunc = euler_positions_nominal[:min_len_local]
        pos_delta_trunc = euler_positions_delta[:min_len_local]
        times_trunc = time_array[:min_len_local]

        # Compute GPD
        diff = pos_delta_trunc - pos_nom_trunc
        gpd = np.linalg.norm(diff, axis=1)

        # Check maximum deviation (warn if exceeds 10 km)
        max_diff = np.max(gpd)
        if max_diff > 10_000:  # 10 km in meters
            print(f"WARNING: Orbit with {delta_key} exceeds 10 km (max diff = {max_diff:.2f} m)")

        # Build a label
        current_delta = delta_values[delta_key]
        if 'v' in delta_key:
            legend_label = f"{delta_key} = {current_delta} m/s"
        else:
            legend_label = f"{delta_key} = {current_delta} m"

        # Plot and store references for legend
        line = ax.plot(times_trunc, gpd, label=legend_label)
        gpd_lines.append(line[0])
        gpd_labels.append(legend_label)

    # Configure the GPD axis
    ax.set_title("All GPD vs Time + Nominal Keplerian Elements (2nd Axis)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("GPD (m)")
    ax.grid(True)

    # 2) Compute Keplerian elements for the NOMINAL orbit
    #    Positions and velocities must be in km, km/s for cartesian_to_keplerian
    positions_km_nom = euler_positions_nominal[:min_length] * 1e-3
    velocities_km_s_nom = euler_velocities_nominal[:min_length] * 1e-3

    inclinations = []
    raans = []
    args_of_periapsis = []
    true_anomalies = []

    for i in range(min_length):
        r_vec = positions_km_nom[i]
        v_vec = velocities_km_s_nom[i]
        kep = CoordinateConversion.cartesian_to_keplerian(r_vec, v_vec, mu=3.986004418e5)
        inclinations.append(kep["inclination"])
        raans.append(kep["RAAN"])
        args_of_periapsis.append(kep["argument_of_periapsis"])
        true_anomalies.append(kep["true_anomaly"])

    # 3) Plot these angles on a SECONDARY y-axis
    ax2 = ax.twinx()  # secondary axis for orbital angles

    # line_i = ax2.plot(time_array, inclinations, 'r', label="Inclination (deg)")
    # line_raan = ax2.plot(time_array, raans, 'g--', label="RAAN (deg)")
    line_omega = ax2.plot(time_array, args_of_periapsis, 'b--', label="Arg of Periapsis (deg)")
    line_nu = ax2.plot(time_array, true_anomalies, 'm--', label="True Anomaly (deg)")

    ax2.set_ylabel("Orbital Angles (deg)")

    # 4) Combine legends from both axes
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="best")

    plt.tight_layout()
    plt.savefig("a3/plots/AEX_all_GPD_plus_nominal_kepler.png", bbox_inches="tight")
    plt.close()

    print("Plotted ALL GPD lines + nominal orbit Keplerian elements on the same figure.")