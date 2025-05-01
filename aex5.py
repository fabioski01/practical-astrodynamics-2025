import numpy as np
import matplotlib.pyplot as plt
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
from a5.base5 import OrbitOptimizer

'''
Assignment A5
Assignment excellence:
Assess the effect of the integration time step

Repeat the optimization you did above for (at least) 10 different values of the integration time step, while keeping the start and stop times unchanged.

Plot the total CPU time your algorithm takes to optimize the initial state vector orbit and the average computational time per optimization iteration (or objective function call) as function of the different integration time steps, by plotting these two quantities in the same plot (using two y-axis).

Plot the CGPD of the optimized orbits as function of the integration time step.

Plot the total CPU time your algorithm takes to optimize the initial state vector orbit as function of the CGPD of the optimized orbits.

'''

# Read TLEs
tle_file = "a5/tle.txt"  # Replace with the path to TLE file
print('A5: creating satellite')
satellite = orbiter.read_tle_from_file(tle_file)

start_time_datetime = datetime(2024, 12, 10, 12, 00, 00, 00, tzinfo=timezone.utc) # my input
end_time_datetime = datetime(2024, 12, 11, 12, 00, tzinfo=timezone.utc) # my input
step = 10  # Time step input (seconds)
stop_time = (end_time_datetime - start_time_datetime).total_seconds()

# if __name__ == "__main__":

initial_state = np.array([-269144.58750509, 22928582.27670226, -18666902.61861848, -2666.87542421, -1600.58964767, -1942.64588973])  # Example initial state
print("Initial State:", initial_state)
step_size = 10
stop_time = stop_time

learning_rate = 1e-3  # Custom learning rate
max_iterations = 150  # Custom maximum iterations
grad_tolerance = 1e-5  # Custom tolerance
CGPD_tolerance = 2000 # in m tolerance for CGPD

# Instantiate the optimizer
optimizer = OrbitOptimizer(
    satellite, start_time_datetime, end_time_datetime, None, initial_state, step_size
)

## SELECT AN INTEGRATOR
optimizer.integration_function = optimizer.new_euler_integrator # Euler starts from 42k of CGPD and takes many iterations (1000s), but has faster iterations
# optimizer.integration_function = optimizer.rk4_integrator # RK4 starts from 10k of CGPD and converges in few iterations (2)

## Assignment excellence
### Assess the effect of the integration time step
# time_steps = [10, 100, 1000]  # Example time step values in seconds
time_steps = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]  # Example time step values in seconds    
optimizer.assess_time_step_effect(time_steps, learning_rate, max_iterations, grad_tolerance, CGPD_tolerance)