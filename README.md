# Four-room Markov chain

How does the magnitude of an eigenvalue determine the convergence time of a four-room Markov chain?

[Open the graphs and data](https://stevenchenjy.github.io/eigenvalue-network-equilibrium/)

## Find it by paper section

| Paper section | Where to look |
| --- | --- |
| 1. Introduction | [Seven crossing chances and Table 2](https://stevenchenjy.github.io/eigenvalue-network-equilibrium/#four-rooms) |
| 2. Background | [Two-room example check](tests/test_baseline.py), [row-vector updates and L1 distance](src/network_models/convergence.py), [equilibrium and eigenvalues](src/network_models/eigen_analysis.py) |
| 3. Process | [Seven-run settings](experiments/baseline/config.json), [annotated update loop](src/network_models/convergence.py#L67-L96), [trajectory CSV](https://stevenchenjy.github.io/eigenvalue-network-equilibrium/#data) |
| 4. Experiment with four rooms | [Transition matrix](src/network_models/matrices.py), [first two moves](https://stevenchenjy.github.io/eigenvalue-network-equilibrium/#first-moves), [Table 2 and interactive graph](https://stevenchenjy.github.io/eigenvalue-network-equilibrium/#four-rooms), [Figure 4](docs/figures/eigenvalue-vs-time.png) |
| 5. What the results mean | [Distance and stopping-step calculation](src/network_models/four_room_reference.py), [Figure 5 and steps 30–31](https://stevenchenjy.github.io/eigenvalue-network-equilibrium/#cutoff-example) |
| 6. Limitations | [Different starting distributions](https://stevenchenjy.github.io/eigenvalue-network-equilibrium/#different-starts) |
| 7. Conclusion and reflection | [Convergence time by eigenvalue magnitude](https://stevenchenjy.github.io/eigenvalue-network-equilibrium/#four-rooms) |
| 8. References and Data | [Summary and full trajectories](https://stevenchenjy.github.io/eigenvalue-network-equilibrium/#data), [software record](docs/software_origin.json) |

In the trajectory CSV, `crossing` marks the seven paper runs and `start` marks the four examples for Section 6 at `c = 0.10`.

## Run in Python

With Python 3.13, open a terminal in this folder.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python run_experiment.py --experiment four-rooms
```

On Windows, use `py -3.13 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1`.

The terminal prints where to find the run report, plots, `summary.csv`, and `traces.csv` in `outputs/`. The report gives the convergence time and the distances around the cutoff. The four-room sweep includes `magnitude_vs_convergence.png`. Use `--experiment different-starts` for Section 6 or run with no options for both sets.

AI helped write and check the code and graphs. Check with the instructor before using generated results in assessed work. [Software record](docs/software_origin.json)
