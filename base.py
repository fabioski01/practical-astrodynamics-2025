from sgp4.api import Satrec
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from datetime import datetime, timezone
from sgp4.conveniences import sat_epoch_datetime
from math import trunc
import matplotlib.cm as cm
import cartopy.crs as ccrs
import cartopy.feature as cfeature


'''
Practical A2 code
Student number 5943183. Selected digits 183. Chosen active satellite not part of constellation:
- International Designator:	2024-167B 
- NORAD Catalog Number: 61183
- Name: GSAT0226 (GALILEO 31)
- Source: ESA
- Launch Date: 2024-09-17
- Launch Site: AFETR
- Decay Date:
-Ops Status: + (operational)
'''

class orbiter:
    def __init__(self, tle_file):
        self.satellite = self.read_tle_from_file(tle_file)

    @staticmethod
    def read_tle_from_file(filename_TLE):
        '''    Function that:
        -reads one file with TLE data

        Args:

        filename_TLE : string
            Path and filename of the TLE data (in .txt)

        Returns:

        satellite: sgp4.wrapper.Satrec object
            object with satellite data readable by sgp4 Satrec functions
        '''
        print('A2: reading TLE')
        with open(filename_TLE, 'r') as file:
            lines = file.readlines()
            for i in range(0, len(lines), 3):  # Read in blocks of 3 lines
                name = lines[i].strip()  # Satellite name
                line1 = lines[i + 1].strip()
                line2 = lines[i + 2].strip()
                # Create a satellite object
                satellite = Satrec.twoline2rv(line1, line2)
        return satellite

    @staticmethod
    def sgp4_propagator(satellite, start_time, step, end_time):
        '''    Function that:
        - generates a time domain, from specified start, stop and time step
        - integrates the orbit over this time domain (i.e., call the relevant routine in the SGP4 library)
        - stores the resulting the time series of position and velocity in a suitable data structure, e.g. a NumPy array.
        
        Args:
        
        satellite : sgp4.wrapper.Satrec object
            Object containing satellite data from TLE, readable by sgp4 functions.

        start_time : datetime object
            Start time as a datetime object
        
        step : float
            Time step in seconds for the propagation.
            Example: 60 for a 1-minute interval between points.
        
        end_time : tuple
            End time as a datetime object
        
        Returns:
        
        positions : numpy.ndarray
            An array of shape (N, 3) containing the satellite's position in the Earth-Centered
            Inertial (ECI) frame. Each row represents the (x, y, z) coordinates in kilometers.
        
        velocities : numpy.ndarray
            An array of shape (N, 3) containing the satellite's velocity in the Earth-Centered
            Inertial (ECI) frame. Each row represents the (vx, vy, vz) components in kilometers
            per second.
        
        times : numpy.ndarray
            An array of Julian dates representing the times at which the positions and velocities
            were computed. The Julian dates include fractional days for sub-day precision.
        '''

        # Convert start and end times to Julian date. JD is Julian Day, FR is Fractional Part (in days)
        print(f"A2: propagating sgp4 with start {start_time} step {step}, end {end_time}")
        start_jd, start_fr = TimeConversion.datetime_to_sgp4time(start_time)
        end_jd, end_fr = TimeConversion.datetime_to_sgp4time(end_time)
        print(f"A2: sgp4 propagation done")    

        # Generate time steps in Julian date format
        jd_range = np.arange(start_jd + start_fr, end_jd + end_fr, step / 86400.0)  # Convert seconds to days

        # Propagate the orbit
        positions = []
        velocities = []
        times = []

        for jd in jd_range:
            e, r, v = satellite.sgp4(jd, 0)  # SGP4 propagation
            if e == 0:  # Check for successful computation
                positions.append(r)
                velocities.append(v)
                times.append(jd)
            else:
                print(f"Propagation error at JD {jd}: Error code {e}")

        # Convert results to arrays for further analysis
        positions = np.array(positions)  # Shape: (N, 3) for x, y, z
        velocities = np.array(velocities)  # Shape: (N, 3) for vx, vy, vz
        times = np.array(times)  # Julian dates

        return positions, velocities, times

class TimeConversion:

    @staticmethod
    def datetime_to_sgp4time(datetime_input):
        """Return two floats that, when added, produce the specified Julian date.

        The first float returned gives the date, while the second float
        provides an additional offset for the particular hour, minute, and
        second of that date.  Because the second float is much smaller in
        magnitude it can, unlike the first float, be accurate down to very
        small fractions of a second.

        Note that the first float, which gives the moment of midnight that
        commences the given calendar date, always carries the fraction
        ``.5`` because Julian dates begin and end at noon.  This made
        Julian dates more convenient for astronomers in Europe, by making
        the whole night belong to a single Julian date.

        This function is a modification of jday to get a datetime object as input.
        The function jday is a simple translation to Python of the C++ routine
        ``jday()`` in Vallado's ``SGP4.cpp``.
        
        Args:

        datetime : datetime object
            
        Returns:

        jd : float
            explained above
        fr : float
            explained above
        """
            
        print(f"A2: converting datetime {datetime_input}")
        
        if not isinstance(datetime_input, datetime):
            raise TypeError(f"Expected datetime object, got {type(datetime_input)}")

        year, mon, day, hr, minute, sec = datetime_input.year, datetime_input.month, datetime_input.day, datetime_input.hour, datetime_input.minute, datetime_input.second

        jd = (367.0 * year
            - 7 * (year + ((mon + 9) // 12.0)) * 0.25 // 1.0
        + 275 * mon / 9.0 // 1.0
        + day
            + 1721013.5)
        fr = (sec + minute * 60.0 + hr * 3600.0) / 86400.0;
        return jd, fr

    @staticmethod
    def datetime_to_mjd(datetime):
        '''
        From slides
        C = trunc((M - 14)/12) (1)
        JD0 = D - 32075 + trunc(1461 * (Y + 4800 + C)/4) (2)
        JD0+ = trunc(367 * (M - 2 - C * 12)/12) (3)
        JD0- = trunc(3 * (trunc((Y + 4900 + C)/100))/4) (4)
        JD = JD0 + F - 0.5 (5)
        MJD = JD - 2400000.5
        '''
        Y, M, D, F = datetime.year, datetime.month, datetime.day, datetime.hour/24
        C = trunc((M - 14)/12)
        JD0 = D - 32075 + trunc(1461 * (Y + 4800 + C)/4)
        JD0 += trunc(367 * (M - 2 - C * 12)/12)
        JD0 -= trunc(3 * (trunc((Y + 4900 + C)/100))/4)
        # JD0, F = datetime_to_sgp4time(datetime)
        JD = JD0 + F - 0.5
        MJD = JD - 2400000.5

        return MJD

class CoordinateConversion:

    @staticmethod
    def cartesian_to_keplerian(r, v, mu=3.986004418e5):
        """
        Converts Cartesian state vectors (position and velocity) into Keplerian orbital elements.

        Parameters:
        -----------
        r : list or numpy.ndarray
            The position vector in Cartesian coordinates [x, y, z], in km.
        v : list or numpy.ndarray
            The velocity vector in Cartesian coordinates [vx, vy, vz], in kilometers per second.
        mu : float, optional
            Standard gravitational parameter of the central body (default is 398600.4418 km^3/s^2 for Earth).

        Returns:
        --------
        dict
            A dictionary containing the following Keplerian orbital elements:
            - "semi_major_axis" : float
                Semi-major axis (a), in kilometers.
            - "eccentricity" : float
                Orbital eccentricity (e), unitless.
            - "inclination" : float
                Inclination (i) in degrees.
            - "RAAN" : float
                Right Ascension of the Ascending Node (Ω) in degrees.
            - "argument_of_periapsis" : float
                Argument of periapsis (ω) in degrees.
            - "true_anomaly" : float
                True anomaly (theta) in degrees.

        Assumptions:
        ------------
        - The central body is assumed to be spherically symmetric.
        - The position and velocity vectors are given in an inertial reference frame.

        Notes:
        ------
        - The function handles elliptical orbits but does not account for hyperbolic or parabolic trajectories.
        - All angles are returned in degrees for compatibility with most orbital mechanics software.

        Example:
        --------
        >>> r = [7000, 0, 0]  # Position in km
        >>> v = [0, 7.5, 1]   # Velocity in km/s
        >>> cartesian_to_keplerian(r, v)
        {
            "semi_major_axis": 7078.137,
            "eccentricity": 0.001,
            "inclination": 1.234,
            "RAAN": 45.678,
            "argument_of_periapsis": 78.901,
            "true_anomaly": 123.456
        }

        """

        # Magnitudes of r and v
        r_mag = np.linalg.norm(r) # m
        v_mag = np.linalg.norm(v) # m/s
        
        # Angular momentum vector
        h = np.cross(r, v) # m^2/s
        h_mag = np.linalg.norm(h)
        
        # Eccentricity vector
        e_vec = (np.cross(v, h) / mu) - (r / r_mag)
        e = np.linalg.norm(e_vec)
        
        # Semi-major axis
        a = 1 / ((2 / r_mag) - (v_mag**2 / mu))
        
        # Inclination
        i = np.arccos(h[2] / h_mag) # z component of h_vec
        
        # Node vector
        n = np.cross([0, 0, 1], h) # Ascending node vector (unit vector aligned with the z-direction cross h):
        n_mag = np.linalg.norm(n)
        
        # Right Ascension of Ascending Node (RAAN)
        Omega = np.arctan2(n[1], n[0])
        if Omega < 0:
            Omega += 2 * np.pi
        
        # Argument of Periapsis
        omega = np.arctan2(
            np.dot(np.cross(n, e_vec), h) / h_mag,
            np.dot(n, e_vec)
        )
        if omega < 0:
            omega += 2 * np.pi
        
        # True Anomaly
        nu = np.arctan2(
            np.dot(np.cross(e_vec, r), h) / h_mag,
            np.dot(e_vec, r)
        )
        if nu < 0:
            nu += 2 * np.pi
        
        return {
            "semi_major_axis": float(a),
            "eccentricity": float(e),
            "inclination": float(np.degrees(i)),
            "RAAN": float(np.degrees(Omega)),
            "argument_of_periapsis": float(np.degrees(omega)),
            "true_anomaly": float(np.degrees(nu)),
        }    

    @staticmethod
    def keplerian_to_cartesian(elements, mu=3.986004418e5):
        """
        Convert Keplerian elements to Cartesian position and velocity vectors.
        
        Parameters:
            elements (list of dict): A list of dictionaries containing Keplerian elements:
                - semi_major_axis (a) in km
                - eccentricity (e)
                - inclination (i) in degrees
                - RAAN (Ω) in degrees
                - argument_of_periapsis (ω) in degrees
                - true_anomaly (theta) in degrees
            mu (float): Gravitational parameter of the central body in km^3/s^2. Default is the value for Earth.
        
        Returns:
            list of tuple: Each tuple contains:
                - position (numpy array): Position vector [x, y, z] in km.
                - velocity (numpy array): Velocity vector [vx, vy, vz] in km/s.
        """
        positions = []
        velocities = []
        for elem in elements:
            # Extract Keplerian elements
            a = elem["semi_major_axis"]
            e = elem["eccentricity"]
            i = np.radians(elem["inclination"])  # Convert to radians
            raan = np.radians(elem["RAAN"])      # Convert to radians
            omega = np.radians(elem["argument_of_periapsis"])  # Convert to radians
            nu = np.radians(elem["true_anomaly"])  # Convert to radians
            
            # Semi-latus rectum
            p = a * (1 - e**2)
            
            # Position in the orbital plane
            r = p / (1 + e * np.cos(nu))  # Radius
            x_orb = r * np.cos(nu)
            y_orb = r * np.sin(nu)
            z_orb = 0
            
            # Velocity in the orbital plane
            h = np.sqrt(mu * p)  # Specific angular momentum
            vx_orb = -mu / h * np.sin(nu)
            vy_orb = mu / h * (e + np.cos(nu))
            vz_orb = 0
            
            # Orbital plane to ECI transformation matrix
            cos_omega = np.cos(omega)
            sin_omega = np.sin(omega)
            cos_raan = np.cos(raan)
            sin_raan = np.sin(raan)
            cos_i = np.cos(i)
            sin_i = np.sin(i)
            
            rotation_matrix = np.array([
                [cos_raan * cos_omega - sin_raan * sin_omega * cos_i,
                -cos_raan * sin_omega - sin_raan * cos_omega * cos_i,
                sin_raan * sin_i],
                [sin_raan * cos_omega + cos_raan * sin_omega * cos_i,
                -sin_raan * sin_omega + cos_raan * cos_omega * cos_i,
                -cos_raan * sin_i],
                [sin_omega * sin_i,
                cos_omega * sin_i,
                cos_i]
            ])
            
            # Transform position and velocity to ECI
            position_orb = np.array([x_orb, y_orb, z_orb])
            velocity_orb = np.array([vx_orb, vy_orb, vz_orb])
            position_eci = rotation_matrix @ position_orb
            velocity_eci = rotation_matrix @ velocity_orb
            
            # Append the results to respective lists
            positions.append(position_eci)
            velocities.append(velocity_eci)

        # Convert results to arrays for further analysis
        positions = np.array(positions)  # Shape: (N, 3) for x, y, z
        velocities = np.array(velocities)  # Shape: (N, 3) for vx, vy, vz

        return positions, velocities

    # @staticmethod
    # def cartesian_to_geographic(positions, times):
    #     """
    #     Convert Cartesian positions to geographic latitude, longitude, and radial distance.
        
    #     Args:
    #         positions (np.ndarray): Nx3 array of Cartesian positions (x, y, z) in km.
    #         times (np.ndarray): 1D array of time values in seconds.

    #     Returns:
    #         list: A list of tuples (time, latitude, longitude, radial_distance).
    #     """
    #     # Constants
    #     EARTH_ROTATION_RATE = 15.04107  # degrees per hour (mean sidereal rate)
    #     SECONDS_PER_HOUR = 3600.0
    #     # Precompute Earth's rotation in degrees per second
    #     earth_rotation_rate_sec = EARTH_ROTATION_RATE / SECONDS_PER_HOUR

    #     results = []

    #     for i, position in enumerate(positions):
    #         x, y, z = position

    #         # Radial distance
    #         r = np.sqrt(x**2 + y**2 + z**2)

    #         # Latitude  
    #         latitude = np.degrees(np.arcsin(z / r))

    #         # Longitude (adjust for Earth's rotation)
    #         longitude = np.degrees(np.arctan2(y, x))
    #         rotated_longitude = longitude + earth_rotation_rate_sec * times[i]
    #         rotated_longitude = (rotated_longitude + 360) % 360  # Normalize to [0, 360)

    #         # Store results as a tuple
    #         results.append((times[i], latitude, rotated_longitude, r))

    #     return results

    @staticmethod
    def cartesian_to_geographic_mod(positions, times, reference_time=None):
        """
        Convert Cartesian positions to geographic latitude, longitude, and radial distance,
        accounting for Earth's rotation using ERA and GMST.
        
        Args:
            positions (np.ndarray): Nx3 array of Cartesian positions (x, y, z) in km.
            times (np.ndarray): 1D array of time values in seconds (since reference_time).
            reference_time (datetime, optional): The reference time (used to calculate GMST).
        
        Returns:
            list: A list of tuples (time, latitude, longitude, radial_distance).
        """
        # Constants
        EARTH_ROTATION_RATE = 15.04107  # degrees per hour (mean sidereal rate)
        SECONDS_PER_HOUR = 3600.0
        GMST_CONSTANT = 18.697375  # Approximate GMST constant at J2000.0
        EARTH_OMEGA = 24.065709824279  # Rotation rate in degrees per day
        
        # Precompute Earth's rotation in degrees per second
        earth_rotation_rate_sec = EARTH_ROTATION_RATE / SECONDS_PER_HOUR
        
        # Default reference time as current time if not provided
        if reference_time is None:
            reference_time = datetime.utcnow()

        # GMST computation for each time step based on the alternative formula
        def calculate_gmst(time_in_seconds):
            # Calculate Julian Date (JD)
            jd = 2451545.0 + (time_in_seconds / 86400.0)  # Convert from seconds to Julian days
            D_UT = jd - 2451545.0  # Number of days since J2000.0

            # GMST in hours at 0h UT
            gmst_hours = (GMST_CONSTANT + EARTH_OMEGA * D_UT) % 24.0  # Normalize to [0, 24)
            return gmst_hours

        results = []

        for i, position in enumerate(positions):
            x, y, z = position

            # Radial distance
            r = np.sqrt(x**2 + y**2 + z**2)

            # Latitude  
            latitude = np.degrees(np.arcsin(z / r))

            # Longitude (adjust for Earth's rotation)
            longitude = np.degrees(np.arctan2(y, x))

            # Calculate GMST (Greenwich Mean Sidereal Time) in hours
            time_in_seconds = times[i]
            gmst = calculate_gmst(time_in_seconds)
            
            # Convert GMST (in hours) to degrees (1 hour = 15 degrees)
            era = gmst * 15.0

            # Adjust longitude with ERA for Earth's rotation
            rotated_longitude = longitude + era
            rotated_longitude = (rotated_longitude + 360) % 360  # Normalize to [0, 360)

            # Store results as a tuple (time, latitude, longitude, radial_distance)
            results.append((times[i], latitude, rotated_longitude, r))

        return results

if __name__ == "__main__":
    # Read TLEs
    tle_file = "a2/tle.txt"  # Replace with the path to TLE file
    satellite = orbiter.read_tle_from_file(tle_file)

    # datetime.datetime.now(datetime.UTC)
    start_time_datetime = datetime(2024, 12, 1, 12, 00, 00, 00, tzinfo=timezone.utc) # my input
    end_time_datetime = datetime(2024, 12, 3, 8, 00, tzinfo=timezone.utc) # my input
    step = 10  # Time step input
    # Define time range for propagation (start, end, and step in seconds)
    positions, velocities, times = orbiter.sgp4_propagator(satellite, start_time_datetime, step, end_time_datetime)

    keplerian_elements = [CoordinateConversion.cartesian_to_keplerian(pos, vel) for pos, vel in zip(positions, velocities)]
    # positions_back, velocities_back = [keplerian_to_cartesian(elements) for elements in keplerian_elements]
    positions_back, velocities_back = CoordinateConversion.keplerian_to_cartesian(keplerian_elements)

    #####################################
    ### PLOTTING ########################
    #####################################
    # Convert Julian dates to elapsed time in seconds
    times_seconds = (times - times[0]) * 86400  # Time relative to start in seconds

    ### CARTESIAN
    # Create figure and subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    # Plot position components on the first subplot
    ax1.plot(times_seconds, positions[:, 0], label="X position component", color='r')
    ax1.plot(times_seconds, positions[:, 1], label="Y", color='g')
    ax1.plot(times_seconds, positions[:, 2], label="Z", color='b')
    ax1.plot(times_seconds, np.linalg.norm(positions[:], axis=1), label="Radius", color='y', linestyle='--')
    ax1.set_title("Position vs. Time")
    ax1.set_ylabel("Position (km)")
    ax1.legend()
    ax1.grid()
    # Plot velocity components on the second subplot
    ax2.plot(times_seconds, velocities[:, 0], label="X velocity component (Vx)", color='r', linestyle='-')
    ax2.plot(times_seconds, velocities[:, 1], label="Vy", color='g', linestyle='-')
    ax2.plot(times_seconds, velocities[:, 2], label="Vz", color='b', linestyle='-')
    ax2.plot(times_seconds, np.linalg.norm(velocities[:], axis=1), label="Velocity module", color='y', linestyle='--')
    ax2.set_title("Velocity vs. Time")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Velocity (km/s)")
    ax2.legend()
    ax2.grid()
    # Adjust layout
    plt.tight_layout()
    plt.savefig('a2/plots/cartesian_original.png')

    ### KEPLERIAN
    # Extract orbital parameters
    semi_major_axes = [elem["semi_major_axis"] for elem in keplerian_elements]
    eccentricities = [elem["eccentricity"] for elem in keplerian_elements]
    inclinations = [elem["inclination"] for elem in keplerian_elements]
    RAANs = [elem["RAAN"] for elem in keplerian_elements]
    arguments_of_periapsis = [elem["argument_of_periapsis"] for elem in keplerian_elements]
    true_anomalies = [elem["true_anomaly"] for elem in keplerian_elements]

    # Create the 3x2 grid of subplots
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)

    # Function to apply ScalarFormatter to y-axis
    def set_plain_yaxis(ax):
        ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        ax.ticklabel_format(style='plain', axis='y')

    # Plot each quantity with thinner lines and grid
    axes[0, 0].plot(times_seconds, semi_major_axes, marker='o', markersize=0.5, linewidth=1, label='Semi-Major Axis')
    axes[0, 0].set_ylabel('Semi-Major Axis (km)')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    set_plain_yaxis(axes[0, 0])

    axes[0, 1].plot(times_seconds, eccentricities, marker='o', markersize=0.5, linewidth=1, color='orange', label='Eccentricity')
    axes[0, 1].set_ylabel('Eccentricity')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    set_plain_yaxis(axes[0, 1])

    axes[1, 0].plot(times_seconds, inclinations, marker='o', markersize=0.5, linewidth=1, color='green', label='Inclination')
    axes[1, 0].set_ylabel('Inclination (deg)')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    set_plain_yaxis(axes[1, 0])

    axes[1, 1].plot(times_seconds, RAANs, marker='o', markersize=0.5, linewidth=1, color='red', label='RAAN')
    axes[1, 1].set_ylabel('RAAN (deg)')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    set_plain_yaxis(axes[1, 1])

    axes[2, 0].plot(times_seconds, arguments_of_periapsis, marker='o', markersize=0.5, linewidth=1, color='purple', label='Arg. of Periapsis')
    axes[2, 0].set_ylabel('Argument of Periapsis (deg)')
    axes[2, 0].set_xlabel('Time from start of propagation (s)')
    axes[2, 0].legend()
    axes[2, 0].grid(True)
    set_plain_yaxis(axes[2, 0])

    axes[2, 1].plot(times_seconds, true_anomalies, marker='o', markersize=0.5, linewidth=0, color='brown', label='True Anomaly')
    axes[2, 1].set_ylabel('True Anomaly (deg)')
    axes[2, 1].set_xlabel('Time from start of propagation (s)')
    axes[2, 1].legend()
    axes[2, 1].grid(True)
    set_plain_yaxis(axes[2, 1])

    # Adjust layout
    fig.suptitle('Osculating Keplerian Elements over Time', fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('a2/plots/kepl_elements.png')

    ### RESIDUALS
    # Create figure and subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    # Plot position components on the first subplot
    ax1.plot(times_seconds, positions[:, 0]-positions_back[:, 0], label="deltaX", color='r')
    ax1.plot(times_seconds, positions[:, 1]-positions_back[:, 1], label="deltaXY", color='g')
    ax1.plot(times_seconds, positions[:, 2]-positions_back[:, 2], label="deltaXZ", color='b')
    ax1.plot(times_seconds, np.linalg.norm(positions[:], axis=1)-np.linalg.norm(positions_back[:], axis=1), label="deltar", color='y', linestyle='--')
    ax1.set_title("Difference in position components and radius vs. Time")
    ax1.set_ylabel("Position (km)")
    ax1.legend()
    ax1.grid()
    # Plot velocity components on the second subplot
    ax2.plot(times_seconds, velocities[:, 0]-velocities_back[:, 0], label="deltaVx", color='r', linestyle='-')
    ax2.plot(times_seconds, velocities[:, 1]-velocities_back[:, 1], label="deltaVy", color='g', linestyle='-')
    ax2.plot(times_seconds, velocities[:, 2]-velocities_back[:, 2], label="deltaVz", color='b', linestyle='-')
    ax2.plot(times_seconds, np.linalg.norm(velocities[:], axis=1)-np.linalg.norm(velocities_back[:], axis=1), label="delta|V|", color='y', linestyle='--')
    ax2.set_title("Difference in velocity components and magnitude vs. Time")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Velocity (km/s)")
    ax2.legend()
    ax2.grid()
    # Adjust layout
    plt.tight_layout()
    plt.savefig('a2/plots/cartesian_residuals.png')

    # Create the 3x2 grid of subplots
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    # Plot each quantity with thinner lines and grid
    axes[0, 0].plot(times_seconds, positions[:, 0]-positions_back[:, 0], label="deltaX", color='r')
    axes[0, 0].set_ylabel('Difference in x position (km)')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    axes[1, 0].plot(times_seconds, positions[:, 1]-positions_back[:, 1], label="deltaY", color='g')
    axes[1, 0].set_ylabel('Difference in y position (km)')
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    axes[2, 0].plot(times_seconds, positions[:, 2]-positions_back[:, 2], label="deltaZ", color='b')
    axes[2, 0].set_ylabel('Difference in z position (km)')
    axes[2, 0].legend()
    axes[2, 0].grid(True)

    axes[0, 1].plot(times_seconds, velocities[:, 0]-velocities_back[:, 0], label="deltaVx", color='r', linestyle='-')
    axes[0, 1].set_ylabel('Difference in Vx (km/s)')
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    axes[1, 1].plot(times_seconds, velocities[:, 1]-velocities_back[:, 1], label="deltaVy", color='g', linestyle='-')
    axes[1, 1].set_ylabel('Difference in Vy (km/s)')
    axes[1, 1].set_xlabel('Time from start of propagation (s)')
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    axes[2, 1].plot(times_seconds, velocities[:, 2]-velocities_back[:, 2], label="deltaVz", color='b', linestyle='-')
    axes[2, 1].set_ylabel('Difference in Vz (km/s)')
    axes[2, 1].set_xlabel('Time from start of propagation (s)')
    axes[2, 1].legend()
    axes[2, 1].grid(True)

    # Adjust layout
    fig.suptitle('Residual of cartesian states over time', fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('a2/plots/cartesian_residuals_subfigures.png')

    mean_motion = satellite.no_kozai  # Radians per minute
    # Orbital period in seconds
    orbital_period = (2 * np.pi) / mean_motion * 60  # Convert minutes to seconds
    # # Given orbital period (in seconds)
    # orbital_period = 86164  # Example: 1 sidereal day in seconds

    # Example parameters for amplitude and offset for each subplot
    amplitudes = [4e-11, 3e-11, -3e-11, 4e-15, 4e-15, 4e-15]  # Customize amplitude for each subplot
    # phases = [-20000, -5000, +5000, +20000, +20000, -10000]  # Customize offset for each subplot
    phases = [np.pi-0.3, -0.5+np.pi / 3, +0.9+np.pi / 3, 0.6+np.pi, -0.7+np.pi, np.pi / 2]  # Phase shifts for horizontal offset

    # Generate sinusoidal data with horizontal phase shifts
    sinusoidal_times = np.linspace(0, max(times_seconds), len(times_seconds))
    sinusoidal = [
        amplitudes[i] * np.sin(2 * np.pi * sinusoidal_times / orbital_period + phases[i])
        for i in range(len(amplitudes))
    ]

    # Create the 3x2 grid of subplots
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)

    # Plot each quantity with the sinusoidal overlay
    axes[0, 0].plot(times_seconds, positions[:, 0] - positions_back[:, 0], label="deltaX", color='r')
    axes[0, 0].plot(sinusoidal_times, sinusoidal[0], label="Sinusoidal", linestyle="--", color="black")
    axes[0, 0].set_ylabel('Difference in x position (km)')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    axes[1, 0].plot(times_seconds, positions[:, 1] - positions_back[:, 1], label="deltaY", color='g')
    axes[1, 0].plot(sinusoidal_times, sinusoidal[1], label="Sinusoidal", linestyle="--", color="black")
    axes[1, 0].set_ylabel('Difference in y position (km)')
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    axes[2, 0].plot(times_seconds, positions[:, 2] - positions_back[:, 2], label="deltaZ", color='b')
    axes[2, 0].plot(sinusoidal_times, sinusoidal[2], label="Sinusoidal", linestyle="--", color="black")
    axes[2, 0].set_ylabel('Difference in z position (km)')
    axes[2, 0].legend()
    axes[2, 0].grid(True)

    axes[0, 1].plot(times_seconds, velocities[:, 0] - velocities_back[:, 0], label="deltaVx", color='r')
    axes[0, 1].plot(sinusoidal_times, sinusoidal[3], label="Sinusoidal", linestyle="--", color="black")
    axes[0, 1].set_ylabel('Difference in Vx (km/s)')
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    axes[1, 1].plot(times_seconds, velocities[:, 1] - velocities_back[:, 1], label="deltaVy", color='g')
    axes[1, 1].plot(sinusoidal_times, sinusoidal[4], label="Sinusoidal", linestyle="--", color="black")
    axes[1, 1].set_ylabel('Difference in Vy (km/s)')
    axes[1, 1].set_xlabel('Time from start of propagation (s)')
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    axes[2, 1].plot(times_seconds, velocities[:, 2] - velocities_back[:, 2], label="deltaVz", color='b')
    axes[2, 1].plot(sinusoidal_times, sinusoidal[5], label="Sinusoidal", linestyle="--", color="black")
    axes[2, 1].set_ylabel('Difference in Vz (km/s)')
    axes[2, 1].set_xlabel('Time from start of propagation (s)')
    axes[2, 1].legend()
    axes[2, 1].grid(True)

    # Adjust layout
    fig.suptitle('Residual of cartesian states over time with sinusoidal overlay', fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('a2/plots/cartesian_residuals_sinusoidal.png')

    # Compute differences
    delta_positions = positions_back - positions
    delta_velocities = velocities_back - velocities

    # Define function to compute statistical metrics
    def compute_statistics(data):
        return {
            "Mean": np.mean(data),
            "Median": np.median(data),
            "Std Dev": np.std(data),
            "RMS": np.sqrt(np.mean(data**2)),
            "Variance": np.var(data),
        }

    # Compute statistics for each component
    stats = {
        "Delta X (Position)": compute_statistics(delta_positions[:, 0]),
        "Delta Y (Position)": compute_statistics(delta_positions[:, 1]),
        "Delta Z (Position)": compute_statistics(delta_positions[:, 2]),
        "Delta Vx (Velocity)": compute_statistics(delta_velocities[:, 0]),
        "Delta Vy (Velocity)": compute_statistics(delta_velocities[:, 1]),
        "Delta Vz (Velocity)": compute_statistics(delta_velocities[:, 2]),
    }

    # Prepare data for bar plot
    components = list(stats.keys())
    metrics = list(stats[components[0]].keys())
    data = np.array([[stats[comp][metric] for metric in metrics] for comp in components])

    # Create a table plot
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis("tight")
    ax.axis("off")

    # Create table data with scientific notation
    table_data = [[""] + metrics]  # Header row
    for i, component in enumerate(components):
        row = [component] + [f"{data[i, j]:.3e}" for j in range(len(metrics))]
        table_data.append(row)

    # Add the table to the plot
    table = ax.table(
        cellText=table_data,
        colWidths=[0.25] + [0.15] * len(metrics),
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)

    # Add title
    plt.title("Statistical Summary of Differences between the Cartesian orbit and the residual Cartesian orbit states", fontsize=16)

    # Save and show plot
    plt.tight_layout()
    plt.savefig("a2/plots/cartesian_residuals_table.png")

    #####################################
    ### ASSIGNMENT EXCELLENCE ###########
    #####################################

    # # Convert to geographic coordinates
    # geographic_orbit = CoordinateConversion.cartesian_to_geographic(positions, times_seconds)

    # # Extract data
    # times = [entry[0] for entry in geographic_orbit]
    # latitudes = [entry[1] for entry in geographic_orbit]
    # longitudes = [entry[2] for entry in geographic_orbit]
    # radial_distances = [entry[3] for entry in geographic_orbit]

    # # Normalize longitude to [-180, 180] for better ground track visualization
    # normalized_longitudes = [(lon + 180) % 360 - 180 for lon in longitudes]

    # # Plotting
    # fig, axs = plt.subplots(2, 1, figsize=(10, 10))

    # # Plotting
    # fig, ax = plt.subplots(figsize=(10, 6))

    # # Radial Distance vs. Time
    # ax.plot(times, radial_distances, marker='o', markersize=0.5, linewidth=1, color='green', label="Radial Distance")
    # ax.set_title("Radial Distance Over Time")
    # ax.set_xlabel("Time (s)")
    # ax.set_ylabel("Radial Distance (km)")
    # ax.grid(True)
    # ax.legend()

    # # Save the plot
    # plt.tight_layout()
    # plt.savefig('a2/plots/corotating_radial.png')

    # # Normalize time for color gradient (0 to 1)
    # norm_times = (np.array(times) - min(times)) / (max(times) - min(times))
    # colors = cm.plasma(norm_times)  # Use a colormap (e.g., 'plasma', 'viridis', etc.)

    # # Plot with Earth map background
    # fig, ax = plt.subplots(figsize=(12, 6), subplot_kw={"projection": ccrs.PlateCarree()})

    # # Add Earth map features
    # ax.stock_img()  # Add a simple Earth map
    # ax.coastlines()  # Add coastlines
    # ax.gridlines(draw_labels=True, color="gray", alpha=0.5, linestyle="--")

    # # Plot ground track
    # for i in range(len(latitudes) - 1):
    #     ax.plot(
    #         normalized_longitudes[i:i + 2],
    #         latitudes[i:i + 2],
    #         color=colors[i],
    #         linewidth=0,  # Set line width to 0
    #         marker="o",
    #         markersize=2,
    #         transform=ccrs.PlateCarree(),  # Transform coordinates to map projection
    #     )

    # # Add color bar to show time progression
    # sm = cm.ScalarMappable(cmap="plasma", norm=plt.Normalize(vmin=min(times), vmax=max(times)))
    # sm.set_array([])  # Necessary for ScalarMappable to work properly
    # cbar = plt.colorbar(sm, ax=ax, orientation="horizontal", label="Time (s)")

    # # Labels and Title
    # ax.set_title("Ground Track with time legend")
    # plt.savefig('a2/plots/corotating_gradient_with_map.png')


    ###################à
    # MOD

    # Convert to geographic coordinates
    geographic_orbit_MOD = CoordinateConversion.cartesian_to_geographic_mod(positions, times_seconds)

    # Extract data
    times = [entry[0] for entry in geographic_orbit_MOD]
    latitudes = [entry[1] for entry in geographic_orbit_MOD]
    longitudes = [entry[2] for entry in geographic_orbit_MOD]
    radial_distances = [entry[3] for entry in geographic_orbit_MOD]

    # Normalize longitude to [-180, 180] for better ground track visualization
    normalized_longitudes = [(lon + 180) % 360 - 180 for lon in longitudes]

    # Plotting
    fig, axs = plt.subplots(2, 1, figsize=(10, 10))

    # Plotting
    fig, ax = plt.subplots(figsize=(10, 6))

    # Radial Distance vs. Time
    ax.plot(times, radial_distances, marker='o', markersize=0.5, linewidth=1, color='green', label="Radial Distance")
    ax.set_title("Radial Distance Over Time")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Radial Distance (km)")
    ax.grid(True)
    ax.legend()

    # Save the plot
    plt.tight_layout()
    plt.savefig('a2/plots/corotating_radial_mod.png')

    # Normalize time for color gradient (0 to 1)
    norm_times = (np.array(times) - min(times)) / (max(times) - min(times))
    colors = cm.plasma(norm_times)  # Use a colormap (e.g., 'plasma', 'viridis', etc.)

    # Plot with Earth map background
    fig, ax = plt.subplots(figsize=(12, 6), subplot_kw={"projection": ccrs.PlateCarree()})

    # Add Earth map features
    ax.stock_img()  # Add a simple Earth map
    ax.coastlines()  # Add coastlines
    ax.gridlines(draw_labels=True, color="gray", alpha=0.5, linestyle="--")

    # Plot ground track
    for i in range(len(latitudes) - 1):
        ax.plot(
            normalized_longitudes[i:i + 2],
            latitudes[i:i + 2],
            color=colors[i],
            linewidth=0,  # Set line width to 0
            marker="o",
            markersize=2,
            transform=ccrs.PlateCarree(),  # Transform coordinates to map projection
        )

    # Add color bar to show time progression
    sm = cm.ScalarMappable(cmap="plasma", norm=plt.Normalize(vmin=min(times), vmax=max(times)))
    sm.set_array([])  # Necessary for ScalarMappable to work properly
    cbar = plt.colorbar(sm, ax=ax, orientation="horizontal", label="Time (s)")

    # Labels and Title
    ax.set_title("Ground Track with time legend")
    plt.savefig('a2/plots/corotating_gradient_with_map_mod.png')