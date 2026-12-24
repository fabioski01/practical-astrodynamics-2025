# Practical astrodynamics: orbit propagation and fitting for a Galileo satellite

Numerical orbit propagation written from scratch in Python: integrators, orbital disturbances, coordinate conversions and an orbit fit. The test case is GSAT0226 (Galileo 31), and SGP4 is the reference orbit.

I wrote it for the course AE4894 Practical Astrodynamics of the MSc in Aerospace Engineering at TU Delft, and improved it in December 2026.

![Ground track of Galileo 31](plots/2/corotating_gradient_with_map_mod.png)

## Results

**Accuracy.** After one day of RK4 integration, starting from the same state as SGP4:

| Force model | Average difference from SGP4 | Largest difference |
|---|---|---|
| Central gravity | 6.3 km | 11.4 km |
| Central gravity and J2 | 0.3 km | 0.6 km |

**Integrators.** The semi-implicit Euler integrator is first order: a step 10 times smaller gives an error 10 times smaller. For RK4, step sizes of up to 20 s make no visible difference, and what remains comes from the forces left out of the model.

![Difference between integrators against step size](plots/3/AEX_CGPD.png)

**Disturbances.** Average size along the orbit:

| Disturbance | Acceleration (m/s²) |
|---|---|
| J2 (flattening of the Earth) | 3.8 × 10⁻⁵ |
| Sun and Moon gravity | 6.0 × 10⁻⁶ |
| Solar radiation pressure | 9.1 × 10⁻⁸ |
| Atmospheric drag | 2.0 × 10⁻¹⁴ |

**Orbit fit.** Gradient descent corrects a wrong initial state (about 700 m and 0.07 m/s off). The average difference from SGP4 over one day falls from 17.2 km to 0.23 km in 200 iterations.

![Convergence of the orbit fit](plots/5/convergence_plot_RK4_200_100.png)

"Average difference" is the root mean square over time of the distance between the two orbits, called CGPD in the code.

## Files

| File | Content |
|---|---|
| `base1.py` | SGP4 propagation from a two-line element set |
| `base2.py` | Cartesian and Keplerian conversions, ground track |
| `base3.py` | Semi-implicit Euler and RK4 integrators, comparison with SGP4 |
| `base4.py` | J2, solar radiation pressure with eclipses, drag, Sun and Moon gravity |
| `base5.py` | Orbit fit with gradient descent |
| `aex3_alternative_integrator.py` | Euler and RK4 for steps from 0.05 to 20 s |
| `aex3_stability.py` | Sensitivity to small changes in the initial state |
| `aex5.py` | Effect of the time step on the orbit fit |
| `plots/` | All figures |

## Run it

```bash
pip install -r requirements.txt
python base4.py     # each script runs on its own and saves its figures in plots/
```

Run the scripts from this folder. Most take from a few seconds to about two minutes. `aex3_alternative_integrator.py` and `aex5.py` take around ten minutes.

## Limitations

- The Sun and Moon stay at a fixed position during each run, although the Moon moves about 13° per day.
- The gravity field stops at J2, and the fit uses only central gravity and J2.
- SGP4 is itself an approximate model, so differences of a few hundred metres are not all errors of the integrator.
- Inertial coordinates are those of SGP4 (TEME), treated as fixed.
