from sgp4.api import Satrec, jday
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from datetime import datetime
from sgp4.conveniences import sat_epoch_datetime
import pytz

'''
Practical A1 code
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
    with open(filename_TLE, 'r') as file:
        lines = file.readlines()
        for i in range(0, len(lines), 3):  # Read in blocks of 3 lines
            name = lines[i].strip()  # Satellite name
            line1 = lines[i + 1].strip()
            line2 = lines[i + 2].strip()
            # Create a satellite object
            satellite = Satrec.twoline2rv(line1, line2)
    return satellite

# Read TLEs
tle_file = "tle.txt"  # Replace with the path to your TLE file
satellite = read_tle_from_file(tle_file)

# print(f"Satellite Name: {name}")
print(f"Inclination: {np.rad2deg(satellite.inclo)} degrees")
print(f"RAAN: {np.rad2deg(satellite.nodeo)} degrees")
print(f"Eccentricity: {satellite.ecco}")
print(f"Mean Motion: {satellite.no_kozai} revs/day")
print()

def sgp4_propagator(satellite, start_time, step, end_time):
    '''    Function that:
    - generates a time domain, from specified start, stop and time step
    - integrates the orbit over this time domain (i.e., call the relevant routine in the SGP4 library)
    - stores the resulting the time series of position and velocity in a suitable data structure, e.g. a NumPy array.
    
    Args:
    
    satellite : sgp4.wrapper.Satrec object
        Object containing satellite data from TLE, readable by sgp4 functions.

    start_time : tuple
        Start time as a tuple in the format (year, month, day, hour, minute, second).
        Example: (2024, 11, 17, 12, 0, 0) for November 17, 2024, 12:00:00 UTC.
    
    step : float
        Time step in seconds for the propagation.
        Example: 60 for a 1-minute interval between points.
    
    end_time : tuple
        End time as a tuple in the format (year, month, day, hour, minute, second).
        Example: (2024, 11, 18, 12, 0, 0) for November 18, 2024, 12:00:00 UTC.
    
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
    start_jd, start_fr = jday(*start_time)
    end_jd, end_fr = jday(*end_time)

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

# Define time range for propagation (start, end, and step in seconds)
start_time = (2024, 11, 17, 12, 0, 0)  # Start: 2024-11-17 12:00:00 UTC
end_time = (2024, 11, 18, 1, 0, 0)    # End: 2024-11-18 01:00:00 UTC
step = 10  # Time step: 60 seconds
positions, velocities, times = sgp4_propagator(satellite, start_time, step, end_time)

# print(f'initial position: {positions[0]} km') # frame?
# print(f'initial radius: {np.linalg.norm(positions[0])} km') # frame?
# print(f'final position: {positions[-1]} km')
# print(f'final radius: {np.linalg.norm(positions[-1])} km') # frame?

# print(f'initial velocities: {velocities[0]} km/s')
# print(f'initial norm: {np.linalg.norm(velocities[0])} km') # frame?
# print(f'final velocities: {velocities[-1]} km/s')
# print(f'final norm: {np.linalg.norm(velocities[-1])} km') # frame?

#####################################
### PLOTTING ########################
#####################################
# Convert Julian dates to elapsed time in seconds
times_seconds = (times - times[0]) * 86400  # Time relative to start in seconds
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
plt.savefig('plots/states')

#####################################
### COMPUTING ANSWERS ###############
#####################################
# TLE Epoch 24321.20557931
sat_epoch_datetime(satellite)
epoch_datetime = sat_epoch_datetime(satellite)
start_time_datetime = datetime(*start_time).replace(tzinfo=pytz.utc)
start_from_epoch_datetime = start_time_datetime - epoch_datetime
start_from_epoch_seconds = start_from_epoch_datetime.total_seconds()
end_time_datetime = datetime(*end_time).replace(tzinfo=pytz.utc)
end_from_epoch_datetime = end_time_datetime - epoch_datetime
end_from_epoch_seconds = end_from_epoch_datetime.total_seconds()
# Initial time in seconds: sf_MDT_OrbTimeIni_NUM_0
sf_MDT_OrbTimeIni_NUM_0 = start_from_epoch_seconds
print(f'sf_MDT_OrbTimeIni_NUM_0 {sf_MDT_OrbTimeIni_NUM_0}')
# Final time in seconds: 
sf_MDT_OrbTimeEnd_NUM_0 = end_from_epoch_seconds
print(f'sf_MDT_OrbTimeEnd_NUM_0 {sf_MDT_OrbTimeEnd_NUM_0}')
# The time step in seconds:
sf_MDT_OrbTimeStep_NUM_0 = step
print(f'sf_MDT_OrbTimeStep_NUM_0 {sf_MDT_OrbTimeStep_NUM_0}')
# Initial 3D position: 
lf_REG_OrbPosIni_NUM_0 = (positions[0]*1000).tolist() # in m
print(f'lf_REG_OrbPosIni_NUM_0 {lf_REG_OrbPosIni_NUM_0}')
# Initial 3D velocity: 
lf_REG_OrbVelIni_NUM_0 = (velocities[0]*1000).tolist() # in m/s
print(f'lf_REG_OrbVelIni_NUM_0 {lf_REG_OrbVelIni_NUM_0}')
# Final 3D position: 
lf_REG_OrbPosEnd_NUM_1 = (positions[-1]*1000).tolist()
print(f'lf_REG_OrbPosEnd_NUM_1 {lf_REG_OrbPosEnd_NUM_1}')
# Final 3D velocity: 
lf_REG_OrbVelEnd_NUM_1 = (velocities[-1]*1000).tolist()
print(f'lf_REG_OrbVelEnd_NUM_1 {lf_REG_OrbVelEnd_NUM_1}')