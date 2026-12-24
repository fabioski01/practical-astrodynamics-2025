import numpy as np
import matplotlib.pyplot as plt
import sys
import os
from datetime import datetime, timezone
from sgp4.conveniences import sat_epoch_datetime
import time
from base2 import orbiter
from base4 import disturbances
from base5 import OrbitOptimizer

"""
Part 5, extra: effect of the integration time step on the accuracy and cost of the fit.
"""

# Read TLEs
tle_file = "tle.txt"  # Replace with the path to TLE file
print('A5: creating satellite')
satellite = orbiter.read_tle_from_file(tle_file)

start_time_datetime = datetime(2024, 12, 10, 12, 00, 00, 00, tzinfo=timezone.utc) # my input
end_time_datetime = datetime(2024, 12, 11, 12, 00, tzinfo=timezone.utc) # my input
step = 10  # Time step input (seconds)
stop_time = (end_time_datetime - start_time_datetime).total_seconds()

# if __name__ == "__main__":

# Same deliberately wrong initial state as in base5.py
initial_state = np.array([-269144.58750509, 22928582.27670226, -18666902.61861848, -2666.87542421, -1600.58964767, -1942.64588973])
initial_state = initial_state + np.array([500, -300, 400, 0.05, -0.03, 0.04])
print("Initial State:", initial_state)

learning_rate = 100  # Initial learning rate
max_iterations = 60  # Custom maximum iterations
grad_tolerance = 1e-5  # Custom tolerance
CGPD_tolerance = 100 # in m tolerance for CGPD

# Integration time steps to compare, in seconds
time_steps = [10, 20, 50, 100, 200, 300, 500, 1000, 1500, 2000]

optimizer = OrbitOptimizer(
    satellite, start_time_datetime, end_time_datetime, None, initial_state, time_steps[0]
)
optimizer.integration_function = optimizer.rk4_integrator
optimizer.assess_time_step_effect(time_steps, learning_rate, max_iterations, grad_tolerance, CGPD_tolerance)
