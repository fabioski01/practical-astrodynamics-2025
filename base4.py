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

from a2.base import orbiter, TimeConversion, CoordinateConversion
from a3.base3 import propagator

'''
Assignment A4
Objectives: 
This assignment intends to challenge you to implement disturbing forces in your orbit integrator.

Use of libraries: 
You must not use any library that computes forces, orbital disturbances or celestial body locations.

Plotting for this assignment:
In all tasks, you are asked to plot radial, inertial longitudinal and latitudinal orbit residuals. These are the epoch-wise signed difference between the spherical coordinates of two orbits in the inertial frame. Do not compute the absolute value of the difference. Subtract the disturbed orbit from the undisturbed orbit.
This is to be done in the same plot, with at least two different y-axis:
- one y-axis for the length quantity (radial difference) and
- another y-axis for the angular quantities (inertial longitudinal and latitudinal differences).
Optionally, you can add a 3rd axis, where inertial longitude and latitude are plotted separately. This makes particular sense if, for example, your orbit is equatorial (small change in the values of latitude) or polar (small change in the values of the inertial longitude).
There are numerous online tutorials on how to do this with python, e.g.:
-matplotlib.axes.Axes.twinx
-How to Make a Plot with Two Different Y-axis in Python with Matplotlib?
Additionally, you must choose a y-axis scale for distance (for radial) and angular (for inertial longitudinal and latitudinal) quantities that allow all lines to be clearly visible in the same plot.
Pay attention to the issue if unwrapping angular quantities, so that you avoid discontinuities in your plots. If your orbit is polar (and only in this case), you will still get discontinuities at the poles even if you unwrap your angular quantities; this is acceptable, but feel free to devise strategies to eliminate these spikes (and report them in the Code excellence).

Reference frames:
The intention in all tasks of this assigment is for the integration to be done in the inertial frame. Therefore, all forces need to be converted back to the inertial frame, so that the integration can take place without having to account for the Coriolis and Centrifugal acceleration terms.
Unlike Earth's gravity, Solar Radiation Pressure (SRP) and Third body perturbations (TBP) depend only on the state of the satellite and some other body that can be expressed in inertial frame. Drag is complicated by the rotation of Earth's atmosphere, but that's a velocity vector that can be easily expressed in the inertial frame.
With Earth's gravity, there is the need to calculate this disturbances on an Earth co-rotating frame, because the origin of those disturbances are also rotating with the Earth. The J2 coefficient, and all zonal coefficients, are a particular case in Earth's gravity because the effect of longitude is homogeneous. This happens to make it possible for us to immediately express this disturbance in the inertial frame, as was done for in slide entitle "Disturbance caused by Earth's oblateness" of lecture 5.
For J2,2 and all non-zonal coefficients, longitude matters as much as latitude. For this assignment, you are not tasked to consider non-zonal coefficients, and this issue is irrelevant.
'''

# Read TLEs
tle_file = "a4/tle.txt"  # Replace with the path to TLE file
print('A4: creating satellite')
satellite = orbiter.read_tle_from_file(tle_file)

# datetime.datetime.now(datetime.UTC)
start_time_datetime = datetime(2024, 12, 10, 12, 00, 00, 00, tzinfo=timezone.utc) # my input
end_time_datetime = datetime(2024, 12, 13, 8, 00, tzinfo=timezone.utc) # my input
step = 10  # Time step input (seconds)

# Sun and Moon position in ECI, considered constant during the simulation
# Sun
sun_ephem =  [2.46065750e+06,  6.91833880e+01, -2.27291274e+07, -1.33502501e+08, -5.78710241e+07] # Julian Day, DeltaT, X (km), Y(km), Z(km)
sun_position_km = [sun_ephem[2], sun_ephem[3], sun_ephem[4]]
sun_position_m = [x * 1000 for x in sun_position_km]
# Moon
moon_ephem =   [2.46065850e+06, 6.91834150e+01, 1.62186719e+05, 2.89484798e+05 , 1.56016360e+05] # Julian Day, DeltaT, X (km), Y(km), Z(km)
moon_position_km = [moon_ephem[2], moon_ephem[3], moon_ephem[4]]
moon_position_m = [x * 1000 for x in moon_position_km]

MU_SUN = 1.32712440018e20 # [m^3/s^2]
MU_MOON = 4.9048695e12 # [m^3/s^2] 

# # Define time range for propagation (start, end, and step in seconds)
# print('A4: propagating sgp4')
# sgp4_positions, sgp4_velocities, sgp4_times = orbiter.sgp4_propagator(satellite, start_time_datetime, step, end_time_datetime)
# # Compute total simulation time in seconds
# stop_time = (end_time_datetime - start_time_datetime).total_seconds()

# # Initial state [x, y, z, vx, vy, vz] (position in meters, velocity in m/s)
# initial_state_euler = [sgp4_positions[0][0]*1000, sgp4_positions[0][1]*1000, sgp4_positions[0][2]*1000, sgp4_velocities[0][0]*1000, sgp4_velocities[0][1]*1000, sgp4_velocities[0][2]*1000]  # Roughly a low Earth orbit

# # # Run the Euler integrator
# print('A4: propagating Euler')
# euler_positions, euler_velocities, euler_times, total_cpu_time, avg_time_per_step = propagator.euler_integrator(initial_state_euler, step, stop_time, propagator.gravitational_acceleration)

class disturbances:
    """
    A collection of static methods for different orbital disturbances.
    """
    def __init__(self, sun_position, moon_position, mu_sun, mu_moon):
        self.sun_position_m = sun_position # this is needed because the srp acceleration needs the sun_position, but it's not in the integrator
        self.moon_position_m = moon_position
        self.mu_sun = mu_sun
        self.mu_moon = mu_moon

    @staticmethod
    def j2_acceleration(position, mu=3.986004418e14, R=6371e3, J2=1.083e-3):
        """
        Computes the gravitational disturbance from J2 in the inertial frame.

        Parameters
        ----------
        position : array-like of length 3
            [x, y, z] in meters (m).
        mu : float, optional
            Earth's gravitational parameter (m^3/s^2). Default is 3.986004418e14.
        R : float, optional
            Earth's mean radius (m). Default is 6371e3.
        J2 : float, optional
            Earth's J2 coefficient. Default is 1.083e-3.

        Returns
        -------
        numpy.ndarray of shape (3,)
            The J2 disturbing acceleration vector [ax, ay, az] in m/s^2.
        """
        x, y, z = position
        r_sq = x**2 + y**2 + z**2
        r = np.sqrt(r_sq)
        if r == 0:
            raise ValueError("Position vector cannot be the zero vector.")

        z2 = z**2
        # r^5 = (r^2)(r^3) = r_sq * r^3
        r5 = r_sq * (r**3)

        # Common factor in J2 acceleration
        factor = 1.5 * J2 * mu * R**2 / r5

        # Earth’s rotation axis is assumed to align with z-axis, so:
        #   a_j2_x = factor * x * (5*z^2 / r^2 - 1)
        #   a_j2_y = factor * y * (5*z^2 / r^2 - 1)
        #   a_j2_z = factor * z * (5*z^2 / r^2 - 3)
        z_term = (5.0 * z2 / r_sq) - 1.0

        a_j2_x = factor * x * z_term
        a_j2_y = factor * y * z_term
        a_j2_z = factor * z * ((5.0 * z2 / r_sq) - 3.0)

        return np.array([a_j2_x, a_j2_y, a_j2_z])
    
    @staticmethod
    def total_acceleration_j2(position):
        """
        Returns total acceleration = central gravity + J2 disturbance.
        position: [x, y, z] in meters.
        """
        a_central = propagator.gravitational_acceleration(position) 
        a_j2      = disturbances.j2_acceleration(position)          
        return a_central + a_j2
    
    @staticmethod
    def compute_eta_doornbos(r_earth_sat, r_earth_sun, R_earth=6371e3, R_sun=695700e3):
        """
        Computes eta = h_g / R_p using Doornbos eqs. (25)-(30).
        
        Parameters
        ----------
        r_earth_sat : np.ndarray (3,)
            Satellite position wrt Earth's center [m].
        r_earth_sun : np.ndarray (3,)
            Sun position wrt Earth's center [m].
        R_earth : float
            Earth's radius [m]. Considering mean radius of 6371 km
        R_sun : float
            Sun's physical radius [m]. Considering 695700 km
        
        Returns
        -------
        float
            eta = h_g / R_p
        """
        # (25) r_os = r_earth_sat - r_earth_sun 
        # but we only need e_os = r_os / ||r_os||
        r_os = r_earth_sat - r_earth_sun
        norm_os = np.linalg.norm(r_os)
        if norm_os == 0:
            # Degenerate: satellite-sun at same coords?
            return 0.0
        
        e_os = r_os / norm_os  # unit vector from Sun to sat
        
        # (26) r_ps = ( e_os · r_earth_sat ) e_os
        dot_prod = np.dot(e_os, r_earth_sat)
        r_ps = dot_prod * e_os
        r_ps_norm = np.linalg.norm(r_ps)
        
        # (27) r_earth_p = r_earth_sat - r_ps
        r_earth_p = r_earth_sat - r_ps
        r_earth_p_norm = np.linalg.norm(r_earth_p)
        
        # (28) h_g = r_earth_p - R_earth
        h_g = r_earth_p_norm - R_earth
        
        # (29) R_p = (r_ps / r_os) * R_sun
        # note that r_ps = ||r_ps||, r_os = ||r_os||
        R_p = (r_ps_norm / norm_os) * R_sun
        
        # (30) eta = h_g / R_p
        if R_p == 0:
            return 0.0
        
        eta = h_g / R_p

        return eta

    @staticmethod
    def shadow_function_fg(eta):
        """
        Doornbos eq. (32):
            f_g(eta) = 1 
                    - (1/pi)*arccos(eta)
                    + (eta/pi)*sqrt(1-eta^2),  for -1 <= eta < 1
                    = 0, for eta < -1
                    = 1, for eta >= 1 
        """
        value = 1 - 1/np.pi * np.arccos(eta) + eta/np.pi * np.sqrt(1 - eta**2)
        return value

    def srp_acceleration(
        self,
        state,
        sun_position,
        B_R=0.02,          # [m^2/kg] ballistic coefficient
        solar_flux=1361.0, # [W/m^2] (at 1 AU)
        c=299792458.0      # speed of light [m/s]
    ):
        """
        Compute SRP acceleration [m/s^2] using Doornbos (2012) penumbra/umbra model,
        treating B_R separately from P.

        Parameters
        ----------
        state : array-like of length 6
            [x, y, z, vx, vy, vz] of satellite, in an Earth-centered inertial frame [m, m/s].
        sun_position : array-like of length 3
            [X_sun, Y_sun, Z_sun] in the same inertial frame [m].
        B_R : float
            Radiation-pressure ballistic coefficient [m^2/kg].
        solar_flux : float
            Solar flux [W/m^2], default ~1361 W/m^2 at 1 AU.
        c : float
            Speed of light in m/s.

        Returns
        -------
        np.ndarray of shape (3,)
            The SRP acceleration vector [ax, ay, az] in m/s^2.
        """
        sat_pos = np.array(state[:3], dtype=float)
        sun_pos = np.array(sun_position, dtype=float)

        # Vector from satellite to Sun
        r_vec = sun_pos - sat_pos
        dist = np.linalg.norm(r_vec)
        if dist < 1e-9:
            # Degenerate: sat and Sun at the same point => no well-defined SRP
            return np.zeros(3, dtype=float)

        # Unit direction from satellite to Sun
        e_hat = r_vec / dist

        # Compute geometry factor eta
        eta = self.compute_eta_doornbos(sat_pos, sun_pos)
        # print(eta) # debug
        # Piecewise function
        if eta < -1:
            # Case with full shadow
            a_srp = np.zeros(3)
        elif -1 <= eta < 1:
            # Case with partial illumination
            f_g = self.shadow_function_fg(eta)
            # Nominal radiation pressure P = W / c [N/m^2]
            P = solar_flux / c  # [N/m^2 per unit mass, effectively m/s^2]
            # SRP acceleration
            a_srp = f_g* B_R * P * e_hat
        elif eta >= 1:
            # Nominal radiation pressure P = W / c [N/m^2]
            P = solar_flux / c  # [N/m^2 per unit mass, effectively m/s^2]
            # Case with full illumination
            a_srp = B_R * P * e_hat

        return a_srp
    
    def total_acceleration_srp(self, state):
        """
        Returns total acceleration = central gravity + SRP disturbance.
        position: [x, y, z] in meters.
        """
        position = [state[0], state[1], state[2]]
        a_central = propagator.gravitational_acceleration(position)
        a_srp      = disturbances.srp_acceleration(self, state, self.sun_position_m)
        return a_central + a_srp
    
    @staticmethod
    def atmospheric_drag_acceleration(
        state,
        ballistic_coeff=0.01,      # B_D [m^2/kg]
        rho_0=1.21e-18,           # mean density at reference altitude [kg/m^3]
        H=9.6e6,                  # scale height [m]
        ref_height=1.5e7,         # reference altitude [m] (15000 km)
        R_earth=6371e3,           # Earth radius [m]
        omega_earth=7.2921159e-5  # Earth's rotation rate [rad/s]
    ):
        """
        Compute the atmospheric drag acceleration [m/s^2] for a satellite in Earth-centered 
        inertial (ECI) coordinates, assuming an exponential density atmosphere rotating with Earth.
        
        Parameters
        ----------
        state : array-like, length 6
            [x, y, z, vx, vy, vz] in ECI [m, m/s].
        ballistic_coeff : float
            The ballistic coefficient B_D = C_D * A / m [m^2/kg].
            Here, 0.01 m^2/kg is assumed as given.
        rho_0 : float
            Mean density [kg/m^3] at the reference altitude. (1.21e-18)
        H : float
            Scale height [m]. (9.6e6 => 9600 km)
        ref_height : float
            Reference altitude [m] where density = rho_0. (1.5e7 => 15000 km)
        R_earth : float
            Earth radius [m]. (6371e3 by default)
        omega_earth : float
            Earth's rotation rate [rad/s]. (~7.2921159e-5)
        
        Returns
        -------
        np.ndarray of shape (3,)
            Drag acceleration in ECI frame [ax, ay, az] [m/s^2].
        """
        # Extract position and velocity in ECI
        x, y, z, vx, vy, vz = state
        r_sat = np.array([x, y, z], dtype=float)
        v_sat = np.array([vx, vy, vz], dtype=float)
        
        # 1) Compute altitude (above Earth's surface or ref altitude).
        #    Approach A: altitude above Earth's surface
        #        alt = ||r_sat|| - R_earth
        #    Approach B: altitude above the reference layer
        #        alt = ||r_sat|| - (R_earth + ref_height)
        #    The latter is consistent with direct usage in the exponent:
        
        r_norm = np.linalg.norm(r_sat)
        # altitude above Earth's surface:
        alt_surf = r_norm - R_earth  
        # altitude above reference altitude:
        alt = alt_surf - (ref_height)  # how far above/below that 15k km layer
        
        # 2) Compute density from the exponential model
        rho = rho_0 * np.exp(-alt / H) if alt >= -ref_height else 0.0
        
        # 3) Compute the velocity of the rotating atmosphere
        #    Earth's rotation vector (about z-axis, ignoring precession or nutation):
        omega_vec = np.array([0.0, 0.0, omega_earth], dtype=float)
        
        # Relative velocity of satellite w.r.t. atmosphere
        v_atmo = np.cross(omega_vec, r_sat)  # rotation velocity of atmosphere at position r_sat
        v_rel = v_sat - v_atmo
        
        # 4) Drag acceleration
        v_rel_norm = np.linalg.norm(v_rel)
        # if v_rel_norm < 1e-10 or rho <= 1e-30:
        #     # If extremely small relative velocity or negligible density => no drag
        #     return np.zeros(3)
        
        # a_drag = -1/2 * B_D * rho * |v_rel| * v_rel
        # sign is negative b/c drag opposes v_rel
        a_drag = -0.5 * ballistic_coeff * rho * v_rel_norm * v_rel
        
        return a_drag
    
    def total_acceleration_drag(self, state):
        """
        Returns total acceleration = central gravity + drag disturbance.
        position: [x, y, z] in meters.
        """
        pos = state[:3]
        a_central = propagator.gravitational_acceleration(pos)
        a_drag = self.atmospheric_drag_acceleration(state)
        return a_central + a_drag

    @staticmethod
    def tbp_acceleration_two_bodies(state,
                                    body1_position,
                                    body2_position,
                                    mu_body1,
                                    mu_body2):
        """
        Computes the 3D third-body acceleration due to two external bodies (Body 1 and Body 2).

        Parameters
        ----------
        state : array-like of length 6
            [x, y, z, vx, vy, vz] of the satellite in an Earth-centered inertial frame [m, m/s].
        body1_position : array-like of length 3
            [X1, Y1, Z1] in ECI [m], position of Body 1 wrt Earth.
            (For example, the Sun's position wrt Earth.)
        body2_position : array-like of length 3
            [X2, Y2, Z2] in ECI [m], position of Body 2 wrt Earth.
            (For example, the Moon's position wrt Earth.)
        mu_body1 : float
            Gravitational parameter GM of Body 1 [m^3/s^2].
            (For example, mu_sun ~ 1.32712440018e20 for the Sun.)
        mu_body2 : float
            Gravitational parameter GM of Body 2 [m^3/s^2].
            (For example, mu_moon ~ 4.9048695e12 for the Moon.)

        Returns
        -------
        np.ndarray of shape (3,)
            The total third-body acceleration from both bodies [ax, ay, az] in m/s^2..
        """

        # Extract satellite position from the state
        r_sat = np.array(state[:3], dtype=float)

        # Convert the positions of the two bodies into numpy arrays
        r_body1 = np.array(body1_position, dtype=float)
        r_body2 = np.array(body2_position, dtype=float)

        sat_body1 = r_body1 - r_sat
        sat_body2 = r_body2 - r_sat
        acc_body1 = mu_body1 * (sat_body1/(np.linalg.norm(sat_body1)**3)
                            - body1_position/(np.linalg.norm(body1_position)**3))
        acc_body2 = mu_body2 * (sat_body2/(np.linalg.norm(sat_body2)**3)
                            - body2_position/(np.linalg.norm(body2_position)**3))
        acc = acc_body1 + acc_body2
        return acc

    def total_acceleration_tbp(self, state):
        """
        Returns total acceleration = Earth central gravity + third-body perturbations (Sun + Moon).
        """
        pos = state[:3]
        a_central = propagator.gravitational_acceleration(pos)  # Earth point-mass
        a_tbp = self.tbp_acceleration_two_bodies(state, self.sun_position_m, self.moon_position_m, self.mu_sun, self.mu_moon)
        return a_central + a_tbp

class ExtendedCoordinateConversion(CoordinateConversion):
    @staticmethod
    def cartesian_to_spherical(positions):
        import numpy as np
        x = positions[:, 0]
        y = positions[:, 1]
        z = positions[:, 2]
        r = np.sqrt(x**2 + y**2 + z**2)
        lon = np.arctan2(y, x)       
        lat = np.arcsin(z / r)
        return r, lon, lat


class ExtendedPropagator(propagator):
    @staticmethod
    def euler_integrator_mod(initial_state, time_step, stop_time, acceleration_function):
        """
        Integrates the spacecraft's state using the Euler method and also measures the total computation time.
        
        Args:
            initial_state (list): Initial state vector [x, y, z, vx, vy, vz] in meters and m/s.
            time_step (float): Time step for integration in seconds.
            stop_time (float): Total simulation time in seconds.
            acceleration_function    (function): Function to compute the 3D gravitational acceleration based on position.
        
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
            # Now pass the entire 6D state instead of state[:3]
            acceleration = acceleration_function(state)  
            # acceleration should be a 3-element array: [ax, ay, az]
            
            # Update position and velocity using Euler method
            # velocity = velocity + a * dt
            state[3] += acceleration[0] * time_step
            state[4] += acceleration[1] * time_step
            state[5] += acceleration[2] * time_step

            # position = position + velocity * dt
            state[0] += state[3] * time_step
            state[1] += state[4] * time_step
            state[2] += state[5] * time_step
            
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

if __name__ == "__main__":

    print('A4: propagating sgp4 for Initial State')
    sgp4_positions, sgp4_velocities, sgp4_times = orbiter.sgp4_propagator(satellite, start_time_datetime, step, end_time_datetime)
    # Compute total simulation time in seconds
    stop_time = (end_time_datetime - start_time_datetime).total_seconds()
    # Initial state [x, y, z, vx, vy, vz] (position in meters, velocity in m/s)
    initial_state_euler = [sgp4_positions[0][0]*1000, sgp4_positions[0][1]*1000, sgp4_positions[0][2]*1000, sgp4_velocities[0][0]*1000, sgp4_velocities[0][1]*1000, sgp4_velocities[0][2]*1000]  # Roughly a low Earth orbit

    # Run the Euler integrator
    print('A4: propagating Euler')
    euler_positions, euler_velocities, euler_times, total_cpu_time, avg_time_per_step = propagator.euler_integrator(initial_state_euler, step, stop_time, propagator.gravitational_acceleration)

    #######################################################################################
    ######################################### J2 ##########################################
    #######################################################################################
    # Perform the orbit integration under the effect of J2
    print('A4: propagating sgp4 for Initial State')
    sgp4_positions, sgp4_velocities, sgp4_times = orbiter.sgp4_propagator(satellite, start_time_datetime, step, end_time_datetime)
    # Compute total simulation time in seconds
    stop_time = (end_time_datetime - start_time_datetime).total_seconds()
    # Initial state [x, y, z, vx, vy, vz] (position in meters, velocity in m/s)
    initial_state_euler = [sgp4_positions[0][0]*1000, sgp4_positions[0][1]*1000, sgp4_positions[0][2]*1000, sgp4_velocities[0][0]*1000, sgp4_velocities[0][1]*1000, sgp4_velocities[0][2]*1000]  # Roughly a low Earth orbit
    
    print('A4: propagating Euler with J2 disturbance')
    positions_j2, velocities_j2, times_j2, total_cpu_time_j2, avg_time_per_step_j2 = propagator.euler_integrator(initial_state_euler, step, stop_time, acceleration_function=disturbances.total_acceleration_j2)

    # Report the initial and final positions (in meters) and velocities (in meters per second) of the S/C under the influence of J2
    print("lf_REG_J2PosIni_NUM_0 =", positions_j2[0])
    print("lf_REG_J2VelIni_NUM_0 =", velocities_j2[0])
    print("lf_REG_J2PosEnd_NUM_0.85 =", positions_j2[-1])
    print("lf_REG_J2VelEnd_NUM_0.85 =", velocities_j2[-1])

    # Plot the magnitude of J2 along the orbital positions
    j2_acc_vals = []
    for pos in positions_j2:
        j2_a = disturbances.j2_acceleration(pos)
        j2_acc_vals.append(np.linalg.norm(j2_a))
    j2_acc_vals = np.array(j2_acc_vals)

    plt.figure()
    plt.plot(times_j2, j2_acc_vals, label='|a_J2|')
    plt.xlabel('Time [s]')
    plt.ylabel('J2 acceleration magnitude [m/s^2]')
    plt.title('Magnitude of J2 Acceleration Along the Orbit')
    plt.legend()
    plt.savefig("a4/plots/j2_acceleration.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Plot the effect of J2 in the orbit (residuals)
    # Convert both to spherical
    r_euler, lon_euler, lat_euler = ExtendedCoordinateConversion.cartesian_to_spherical(euler_positions)
    r_j2,   lon_j2,   lat_j2   = ExtendedCoordinateConversion.cartesian_to_spherical(positions_j2)

    # Unwrap angles to avoid 2π jumps
    lon_euler = np.unwrap(lon_euler)
    lon_j2   = np.unwrap(lon_j2)

    # Residual = (undisturbed) - (disturbed)
    delta_r   = r_euler - r_j2
    delta_lon = lon_euler - lon_j2
    delta_lat = lat_euler - lat_j2

    # time_vector = sgp4_times  # or times_j2, assuming same shape

    fig, ax_r = plt.subplots(figsize=(8, 5))
    ax_angle = ax_r.twinx()

    # Plot radial difference [m]
    ax_r.plot(times_j2, delta_r, 'b-', label="Radial diff")
    ax_r.set_xlabel("Time [s]")
    ax_r.set_ylabel("Radial difference [m]", color='b')
    ax_r.tick_params(axis='y', labelcolor='b')

    # Plot angular differences in degrees
    ax_angle.plot(times_j2, np.degrees(delta_lon), 'r--', label="Longitude diff")
    ax_angle.plot(times_j2, np.degrees(delta_lat), 'g--', label="Latitude diff")
    ax_angle.set_ylabel("Angular difference [deg]")
    ax_angle.tick_params(axis='y')

    lines_labels = ax_r.get_legend_handles_labels()
    lines_labels_angle = ax_angle.get_legend_handles_labels()
    ax_r.legend(lines_labels[0] + lines_labels_angle[0],
                lines_labels[1] + lines_labels_angle[1],
                loc="upper right")

    plt.title("Orbit Residuals: Euler (Undisturbed) - J2 Disturbed")
    plt.tight_layout()
    plt.savefig("a4/plots/j2_residuals_Euler.png", dpi=300, bbox_inches='tight')

    #######################################################################################
    ######################################## SRP ##########################################
    #######################################################################################
    # Passing the predetermined sun_position_m from Horizons
    sun_position = sun_position_m
    # Print or store
    print("lf_REG_SunPos_NUM_0.9 =", sun_position) # in m   

    # Create an instance of the Disturbances class, needed for SRP and TBP parameters
    disturbances_obj = disturbances(sun_position=sun_position_m, moon_position=moon_position_m, mu_sun=MU_SUN, mu_moon=MU_MOON)
 
    #####################################################
    # 1) Integrate with SRP only (plus central gravity) #
    #####################################################
    print('A4: propagating sgp4 for Initial State')
    sgp4_positions, sgp4_velocities, sgp4_times = orbiter.sgp4_propagator(satellite, start_time_datetime, step, end_time_datetime)
    # Compute total simulation time in seconds
    stop_time = (end_time_datetime - start_time_datetime).total_seconds()
    # Initial state [x, y, z, vx, vy, vz] (position in meters, velocity in m/s)
    initial_state_euler = [sgp4_positions[0][0]*1000, sgp4_positions[0][1]*1000, sgp4_positions[0][2]*1000, sgp4_velocities[0][0]*1000, sgp4_velocities[0][1]*1000, sgp4_velocities[0][2]*1000]  # Roughly a low Earth orbit

    print('A4: propagating Euler with SRP disturbance')  
    positions_srp, velocities_srp, times_srp, total_cpu_time, avg_time_per_step = \
        propagator.euler_integrator(
            initial_state_euler,
            step,
            stop_time,
            acceleration_function = disturbances_obj.total_acceleration_srp
        )

    #####################################
    # 2) Report initial and final states
    #####################################
    print("lf_REG_SRPPosIni_NUM_0 =", positions_srp[0])       # initial position [m]
    print("lf_REG_SRPVelIni_NUM_0 =", velocities_srp[0])      # initial velocity [m/s]
    print("lf_REG_SRPPosEnd_NUM_0.85 =", positions_srp[-1])   # final position [m]
    print("lf_REG_SRPVelEnd_NUM_0.85 =", velocities_srp[-1])  # final velocity [m/s]

    #############################################################################
    # 3) Plot the Effect of SRP: (Radial, Longitudinal, Latitudinal Differences)
    #############################################################################

    # Convert both orbits to spherical
    r_srp,  lon_srp,  lat_srp  = ExtendedCoordinateConversion.cartesian_to_spherical(positions_srp)

    # Unwrap angles
    lon_srp  = np.unwrap(lon_srp)

    # Compute residuals = (SRP-disturbed - SGP4)
    delta_r   = r_srp - r_euler
    delta_lon = lon_srp - lon_euler
    delta_lat = lat_srp - lat_euler

    # Plot
    fig, ax_r = plt.subplots()
    ax_angle = ax_r.twinx()

    ax_r.plot(times_srp, delta_r, 'b-', label='Radial diff (m)')
    ax_r.set_xlabel("Time [s]")
    ax_r.set_ylabel("Radial diff [m]", color='b')
    ax_r.tick_params(axis='y', labelcolor='b')

    ax_angle.plot(times_srp, np.degrees(delta_lon), 'r--', label='Long diff (deg)')
    ax_angle.plot(times_srp, np.degrees(delta_lat), 'g--', label='Lat diff (deg)')
    ax_angle.set_ylabel("Angular diff [deg]")

    lines_r, labels_r = ax_r.get_legend_handles_labels()
    lines_a, labels_a = ax_angle.get_legend_handles_labels()
    ax_r.legend(lines_r + lines_a, labels_r + labels_a, loc='best')

    plt.title("SRP Orbit Residuals (SRP-disturbed - Euler)")
    plt.tight_layout()
    plt.savefig("a4/plots/SRP_OrbitResiduals_Euler.png", dpi=300, bbox_inches='tight')
    plt.close()

    ############################################
    # 4) Plot the magnitude of SRP acceleration
    ############################################
    srp_acc_vals = []
    for i in range(len(times_srp)):
        # Rebuild the current state
        state_now = np.concatenate((positions_srp[i], velocities_srp[i]))
        # Evaluate the SRP acceleration alone
        # But typically we want just srp_acc magnitude:
        a_srp_vec = disturbances_obj.srp_acceleration(state=state_now, sun_position=sun_position_m)
        srp_acc_vals.append(np.linalg.norm(a_srp_vec))

    srp_acc_vals = np.array(srp_acc_vals)

    plt.figure()
    plt.plot(times_srp, srp_acc_vals, 'm-', label='|a_SRP|')
    plt.xlabel("Time [s]")
    plt.ylabel("SRP acceleration magnitude [m/s^2]")
    plt.title("SRP Acceleration Magnitude Over Time")
    plt.legend()
    plt.tight_layout()
    plt.savefig("a4/plots/SRP_AccelerationMagnitude.png", dpi=300, bbox_inches='tight')
    plt.close()

    #######################################################################################
    ######################################## DRAG #########################################
    #######################################################################################
    # Perform the orbit integration under the effect of Drag
    print('A4: propagating sgp4 for Initial State')
    sgp4_positions, sgp4_velocities, sgp4_times = orbiter.sgp4_propagator(satellite, start_time_datetime, step, end_time_datetime)
    # Compute total simulation time in seconds
    stop_time = (end_time_datetime - start_time_datetime).total_seconds()
    # Initial state [x, y, z, vx, vy, vz] (position in meters, velocity in m/s)
    initial_state_euler = [sgp4_positions[0][0]*1000, sgp4_positions[0][1]*1000, sgp4_positions[0][2]*1000, sgp4_velocities[0][0]*1000, sgp4_velocities[0][1]*1000, sgp4_velocities[0][2]*1000]  # Roughly a low Earth orbit

    ######################################################
    # 1) Integrate with Drag only (plus central gravity)
    ######################################################   
    print('A4: propagating Euler with Drag disturbance')
    positions_drag, velocities_drag, times_drag, total_cpu_time, avg_time_per_step = \
        ExtendedPropagator.euler_integrator_mod(
            initial_state_euler,
            step,
            stop_time,
            acceleration_function = disturbances_obj.total_acceleration_drag
        )

    ############################################
    # 2) Report initial and final states
    ############################################
    print("lf_AEX_DragPosIni_NUM_0 =", positions_srp[0])       # initial position [m]
    print("lf_AEX_DragVelIni_NUM_0 =", velocities_srp[0])      # initial velocity [m/s]
    print("lf_AEX_DragPosEnd_NUM_0.2 =", positions_srp[-1])   # final position [m]
    print("lf_AEX_DragVelEnd_NUM_0.2 =", velocities_srp[-1])  # final velocity [m/s]

    ##############################################################################
    # 3) Plot the Effect of Drag: (Radial, Longitudinal, Latitudinal Differences)
    ##############################################################################   

    # Convert the drag-disturbed orbit to spherical
    r_drag, lon_drag, lat_drag = ExtendedCoordinateConversion.cartesian_to_spherical(positions_drag)

    # Unwrap angles to avoid 2π jumps
    lon_drag = np.unwrap(lon_drag)

    # Compute residuals = (drag-disturbed) - (baseline)
    delta_r   = r_drag  - r_euler
    delta_lon = lon_drag - lon_euler
    delta_lat = lat_drag - lat_euler

    # Plot
    fig, ax_r = plt.subplots()
    ax_angle = ax_r.twinx()

    ax_r.plot(times_drag, delta_r, 'b-', label='Radial diff (m)')
    ax_r.set_xlabel("Time [s]")
    ax_r.set_ylabel("Radial diff [m]", color='b')
    ax_r.tick_params(axis='y', labelcolor='b')

    ax_angle.plot(times_drag, np.degrees(delta_lon), 'r--', label='Long diff (deg)')
    ax_angle.plot(times_drag, np.degrees(delta_lat), 'g--', label='Lat diff (deg)')
    ax_angle.set_ylabel("Angular diff [deg]")

    lines_r, labels_r = ax_r.get_legend_handles_labels()
    lines_a, labels_a = ax_angle.get_legend_handles_labels()
    ax_r.legend(lines_r + lines_a, labels_r + labels_a, loc='best')

    plt.title("Drag Orbit Residuals (Drag-disturbed - Baseline)")
    plt.tight_layout()
    plt.savefig("a4/plots/AEX_Drag_OrbitResiduals.png", dpi=300, bbox_inches='tight')
    plt.close()

    #############################################
    # 4) Plot the magnitude of Drag acceleration
    #############################################

    drag_acc_vals = []

    for i in range(len(times_drag)):
        # Current state for the drag-disturbed orbit
        state_now = np.concatenate((positions_drag[i], velocities_drag[i]))
        # Evaluate the drag acceleration alone
        a_drag_vec = disturbances_obj.atmospheric_drag_acceleration(state_now)

        drag_acc_vals.append(np.linalg.norm(a_drag_vec))

    drag_acc_vals = np.array(drag_acc_vals)

    plt.figure()
    plt.plot(times_drag, drag_acc_vals, 'm-', label='|a_Drag|')
    plt.xlabel("Time [s]")
    plt.ylabel("Drag acceleration magnitude [m/s^2]")
    plt.title("Drag Acceleration Magnitude Over Time")
    plt.legend()
    plt.tight_layout()
    plt.savefig("a4/plots/AEX_Drag_AccelerationMagnitude.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Another one with position:
    # Calculate satellite radius (distance from Earth's center)
    radii_vals = np.linalg.norm(positions_drag, axis=1)  # Magnitude of position vectors

    # Calculate satellite velocity magnitude
    velocity_vals = np.linalg.norm(velocities_drag, axis=1)  # Magnitude of velocity vectors

    # Plot drag acceleration
    plt.figure()
    fig, ax1 = plt.subplots()

    # Drag acceleration plot (left y-axis)
    ax1.plot(times_drag, drag_acc_vals, 'm-')
    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel("Drag acceleration magnitude [m/s^2]", color='m')
    ax1.tick_params(axis='y', labelcolor='m')

    # Add radius plot on a second y-axis
    ax2 = ax1.twinx()
    ax2.plot(times_drag, radii_vals, 'b--')
    ax2.set_ylabel("Radius [m]", color='b')
    ax2.tick_params(axis='y', labelcolor='b')

    # Add velocity plot on a third y-axis
    ax3 = ax1.twinx()
    ax3.spines['right'].set_position(('outward', 60))  # Offset the third axis
    ax3.plot(times_drag, lat_drag, 'g-.')
    ax3.set_ylabel("Latitude [deg]", color='g')
    ax3.tick_params(axis='y', labelcolor='g')

    # Title and layout
    plt.title("Drag Acceleration, Radius, and Latitude Over Time")
    fig.tight_layout()

    # Save the plot
    plt.savefig("a4/plots/AEX_Drag_Additional.png", dpi=300, bbox_inches='tight')

    #######################################################################################
    ######################################## TBP ##########################################
    #######################################################################################
    # Passing the predetermined moon_position_m from Horizons
    moon_position = moon_position_m
    # Print or store
    print("lf_AEX_MoonPos_NUM_0.2 =", moon_position) # in m 

    # Disturbances class already initialized at SRP

    # Perform the orbit integration under the effect of Drag
    print('A4: propagating sgp4 for Initial State')
    sgp4_positions, sgp4_velocities, sgp4_times = orbiter.sgp4_propagator(satellite, start_time_datetime, step, end_time_datetime)
    # Compute total simulation time in seconds
    stop_time = (end_time_datetime - start_time_datetime).total_seconds()
    # Initial state [x, y, z, vx, vy, vz] (position in meters, velocity in m/s)
    initial_state_euler = [sgp4_positions[0][0]*1000, sgp4_positions[0][1]*1000, sgp4_positions[0][2]*1000, sgp4_velocities[0][0]*1000, sgp4_velocities[0][1]*1000, sgp4_velocities[0][2]*1000]  # Roughly a low Earth orbit

    ####################################################
    # 1) Integrate with TBP only (plus central gravity)
    ####################################################
    print('A4: propagating Euler with TBP disturbance')
    positions_tbp, velocities_tbp, times_tbp, total_cpu_time_tbp, avg_time_per_step_tbp = \
        ExtendedPropagator.euler_integrator_mod(
            initial_state_euler,   # [x, y, z, vx, vy, vz] in meters, m/s
            step,
            stop_time,
            acceleration_function=disturbances_obj.total_acceleration_tbp
        )
    
    #####################################
    # 2) Report initial and final states
    #####################################
    print("lf_AEX_TBPPosIni_NUM_0 =", positions_tbp[0])       # initial position [m]
    print("lf_AEX_TBPVelIni_NUM_0 =", velocities_tbp[0])      # initial velocity [m/s]
    print("lf_AEX_TBPPosEnd_NUM_0.2 =", positions_tbp[-1])    # final position [m]
    print("lf_AEX_TBPVelEnd_NUM_0.2 =", velocities_tbp[-1])   # final velocity [m/s]

    #############################################################################
    # 3) Plot the Effect of TBP: (Radial, Longitudinal, Latitudinal Differences)
    #############################################################################
    # Convert orbit to spherical
    r_tbp, lon_tbp, lat_tbp = ExtendedCoordinateConversion.cartesian_to_spherical(positions_tbp)

    # Unwrap angles
    lon_tbp      = np.unwrap(lon_tbp)

    # Residual = (TBP-disturbed) - (baseline)
    delta_r   = r_tbp - r_euler
    delta_lon = lon_tbp - lon_euler
    delta_lat = lat_tbp - lat_euler

    fig, ax_r = plt.subplots()
    ax_angle = ax_r.twinx()

    ax_r.plot(times_tbp, delta_r, 'b-', label='Radial diff (m)')
    ax_r.set_xlabel("Time [s]")
    ax_r.set_ylabel("Radial diff [m]", color='b')
    ax_r.tick_params(axis='y', labelcolor='b')

    ax_angle.plot(times_tbp, np.degrees(delta_lon), 'r--', label='Long diff (deg)')
    ax_angle.plot(times_tbp, np.degrees(delta_lat), 'g--', label='Lat diff (deg)')
    ax_angle.set_ylabel("Angular diff [deg]")

    lines_r, labels_r = ax_r.get_legend_handles_labels()
    lines_a, labels_a = ax_angle.get_legend_handles_labels()
    ax_r.legend(lines_r + lines_a, labels_r + labels_a, loc='best')

    plt.title("TBP Orbit Residuals (TBP-disturbed - Baseline)")
    plt.tight_layout()
    plt.savefig("a4/plots/AEX_TBP_OrbitResiduals.png", dpi=300, bbox_inches='tight')
    plt.close()

    ############################################
    # 4) Plot the magnitude of TBP acceleration
    ############################################
    tbp_acc_vals = []
    for i in range(len(times_tbp)):
        state_now = np.concatenate((positions_tbp[i], velocities_tbp[i]))
        a_tbp_vec = disturbances.tbp_acceleration_two_bodies(state_now, sun_position_m, moon_position_m, mu_body1=MU_SUN, mu_body2=MU_MOON)
        tbp_acc_vals.append(np.linalg.norm(a_tbp_vec))

    tbp_acc_vals = np.array(tbp_acc_vals)

    plt.figure()
    plt.plot(times_tbp, tbp_acc_vals, 'm-', label='|a_TBP|')
    plt.xlabel("Time [s]")
    plt.ylabel("TBP acceleration magnitude [m/s^2]")
    plt.title("TBP Acceleration Magnitude Over Time")
    plt.legend()
    plt.tight_layout()
    plt.savefig("a4/plots/AEX_TBP_AccelerationMagnitude.png", dpi=300, bbox_inches='tight')
    plt.close()
