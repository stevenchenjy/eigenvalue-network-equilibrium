# Eigenvalues and Network Equilibrium

This Python project runs two comparisons with the same four-room model. One changes the probability of moving between groups. The other changes where the probability starts. Both count the steps to get close to equilibrium.

**AI-assisted exploratory software. Instructor approval for assessed use has not been recorded.** See [academic integrity and software provenance](ACADEMIC_INTEGRITY.md).

## Run both experiments

Install Python 3.13 and Git. On macOS or Linux, run these commands in a terminal.

```sh
git clone https://github.com/stevenchenjy/eigenvalue-network-equilibrium.git
cd eigenvalue-network-equilibrium
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python run_experiment.py
```

On Windows, clone the repository and enter the folder as above. In PowerShell, use these commands.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe run_experiment.py
```

The terminal shows each spectral gap, the number of steps, and where to open the run report. Use `--run-id paper` to give the two runs the names `paper-four-rooms` and `paper-different-starts`. Choose a fresh name when you run again.

| Experiment | What changes | What stays fixed |
|---|---|---|
| [Four rooms](experiments/baseline/README.md) | The crossing probability `c`, tested at seven values | All probability starts in Room 1 |
| [Different starts](experiments/starting_distributions/README.md) | The starting probabilities, tested with four vectors | `c = 0.10`, the matrix, and its spectral gap |

To run just one comparison, use one of these commands.

```sh
python run_experiment.py --experiment four-rooms
python run_experiment.py --experiment different-starts
```

## Follow the calculations

![One step from Room 1. Each room in Group A gets (1 − c) / 2. Each room in Group B gets c / 2.](docs/four-room-model.svg)

1. **Build the movement matrix.** A row gives the current room and a column gives the next room. When `c = 0.10`, the first row is `[0.45, 0.45, 0.05, 0.05]`. See [`four_room`](src/network_models/matrices.py).
2. **Find equilibrium and the gap.** Equilibrium stays the same after multiplying by the matrix, so `pi @ P = pi`. To find the gap, set aside one eigenvalue equal to 1, take the largest magnitude of the rest, and subtract it from 1. See [`stationary_distribution` and `spectral_summary`](src/network_models/eigen_analysis.py).
3. **Move the probability one step at a time.** Start with `p0`, and use `current @ matrix` to get the next distribution. Starting in Room 1 with `c = 0.10` gives `[0.45, 0.45, 0.05, 0.05]` after one step and `[0.41, 0.41, 0.09, 0.09]` after two. See [`simulate`](src/network_models/convergence.py).
4. **Count steps.** The L1 distance adds the absolute differences from equilibrium across the four rooms. Stop at the first distance **below 0.001**, checking the start at step 0. For the Room 1 example, step 30 is still above the cutoff and step 31 passes. A case that reaches its step limit with no crossing has no recorded convergence time.

## Read the results

| Open this file | What it shows |
|---|---|
| `outputs/logs/<run-id>/run_report.md` | Steps from the simulation and from the [four-room formula](src/network_models/four_room_reference.py), with the simulated distances just before and at the cutoff |
| `outputs/data/<run-id>/summary.csv` | One row per case and start, including the spectrum, gap, stopping step, and status |
| `outputs/data/<run-id>/traces.csv` | The distribution and distance at each recorded step, including step 0 |
| `outputs/data/<run-id>/case_details.json` | The actual matrices, inputs, and checks |
| `outputs/figures/<run-id>/` | PNG graphs of the comparisons and selected distance curves |
| `outputs/logs/<run-id>/provenance.json` | The configuration, command, software versions, and file fingerprints |

For a new run, write down what you expect before changing an input and running it. For example, choose two starts and decide whether you expect different stopping steps with the same `c`. Use the saved matrices and distances to explain what happened. The formula in the run report is a check for the four-room model. The step count also depends on where probability starts and on the cutoff.

## Change inputs or check the code

Copy an experiment's `config.json` to a new file. Change `parameters.c` or a `starts[].vector` entry while keeping the other input fixed. The four entries of the starting vector must add to 1. Run the new file with `python run_experiment.py --config my-test.json`. Use `python run_experiment.py --help` for more options.

```sh
python -m pytest -q
```

[GitHub Actions](https://github.com/stevenchenjy/eigenvalue-network-equilibrium/actions) runs the tests and both paper comparisons on Python 3.13. [Numerical conventions](docs/numerical_conventions.md) explain extra checks, other distance metrics, and how the plots display very small distances. The repository also has separate configurations for [network structures](experiments/network_structures/README.md) and [cutoff comparisons](experiments/spectral_gap_limits/README.md).

[Software origin](docs/software_origin.json) records the initial inputs and AI assistance. Each Git commit identifies a version of the code. Results and run records are stored locally. Runtime records include local paths, so review them before sharing.
