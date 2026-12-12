# Four-room Markov chain

How does eigenvalue magnitude relate to convergence time in a four-room Markov chain?

[Open the graph and data](https://stevenchenjy.github.io/eigenvalue-network-equilibrium/)

## Find it by paper section

| Paper section | Where to look |
| --- | --- |
| 1. Introduction | [Seven crossing chances and Table 1](https://stevenchenjy.github.io/eigenvalue-network-equilibrium/#four-rooms) |
| 2. Background | [Two-room example check](tests/test_baseline.py), [row-vector updates and L1 distance](src/network_models/convergence.py), [equilibrium and eigenvalues](src/network_models/eigen_analysis.py) |
| 3. Process | [Seven-run settings](experiments/baseline/config.json), [annotated update loop](src/network_models/convergence.py#L67-L83), [trajectory CSV](https://stevenchenjy.github.io/eigenvalue-network-equilibrium/#data) |
| 4. Experiment with four rooms | [Transition matrix](src/network_models/matrices.py), [first two moves](https://stevenchenjy.github.io/eigenvalue-network-equilibrium/#first-moves), [Table 1 and convergence graph](https://stevenchenjy.github.io/eigenvalue-network-equilibrium/#four-rooms), [Figure 4](docs/figures/eigenvalue-vs-time.png) |
| 5. What the results mean | [Difference-pattern and L1 checks](tests/test_baseline.py), [steps 30–31](https://stevenchenjy.github.io/eigenvalue-network-equilibrium/#cutoff-example) |
| 7. Conclusion and reflection | [Convergence time by eigenvalue magnitude](https://stevenchenjy.github.io/eigenvalue-network-equilibrium/#four-rooms) |
| 8. References and Data | [Summary and full trajectories](https://stevenchenjy.github.io/eigenvalue-network-equilibrium/#data), [software record](docs/software_origin.json) |

The website is a fixed demonstration of the seven runs in Table 1. Python and the browser both find convergence time by repeated matrix multiplication and L1 distance. Eigenvalue magnitude explains the fraction of distance left after each move from step 1 onward. Editing the Python settings changes your local runs; it does not change the website's table or downloads.

Python reports the eigenvalue magnitude as `abs(1 - 2*c)`, matching the paper, and retains NumPy's eigenvalues as a numerical consistency check.

## Run in Python

Use Python 3.13 and the **complete repository folder**, including `src/` and `experiments/`. Download and extract the whole ZIP or clone the repository. Copying only `run_experiment.py` is not enough. Open a terminal in the folder containing `run_experiment.py` and `plot_results.py`.

On macOS or Linux:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python run_experiment.py --run-id teacher-check
.venv/bin/python plot_results.py --run-id teacher-check
```

On Windows, in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe run_experiment.py --run-id teacher-check
.\.venv\Scripts\python.exe plot_results.py --run-id teacher-check
```

These commands use the virtual environment's Python directly, so activation is not needed. The first script generates the numbers. The second reads those saved numbers and makes the graphs; it does not run the experiment again.

| Step | Saved output |
| --- | --- |
| `run_experiment.py --run-id teacher-check` | `outputs/data/teacher-check/summary.csv`, `traces.csv`, and `case_details.json`; the settings, report, and provenance are in `outputs/logs/teacher-check/` |
| `plot_results.py --run-id teacher-check` | `outputs/figures/teacher-check/magnitude_vs_convergence.png` and `distance_traces.png`; `plot_provenance.json` is in the run's log folder |

The report gives the convergence time and the distances just before and at the cutoff crossing. You can inspect the CSV files before drawing any graphs. The saved input files remain unchanged when graphing. If graphing fails, the numerical data and its report remain available.

Choose a fresh run ID for another numerical run, such as `teacher-check-2`. Existing data and graph runs are refused rather than overwritten. Both scripts accept `--output-root path/to/results`; use the same root for both steps.

If you only need the numerical data, you can use `.venv/bin/python -m pip install .` instead of installing the full lock file. This installs NumPy without Matplotlib. To add plotting later, use `.venv/bin/python -m pip install ".[plot]"`. On Windows, use `.\.venv\Scripts\python.exe` in place of `.venv/bin/python`.

## Change the inputs

The [settings file](experiments/baseline/config.json) contains the seven paper cases. Copy it to a new file, such as `my-settings.json`, before trying a change. Keep the original file for reproducing Table 1.

| Setting | Where to edit it | Meaning |
| --- | --- | --- |
| Crossing chance | `parameters.c` inside a case | Chance of moving to the other group. The paper uses seven values from 0.01 to 0.40. |
| Starting distribution | `starts` → `vector` inside a case | Four nonnegative probabilities in Room 1–4 order that add to 1. The paper starts at `[1, 0, 0, 0]`. |
| Cutoff | `epsilon` near the top | Positive L1 distance that the run must fall strictly below. The paper uses `0.001`. |
| Step limit | `max_steps` near the top | Maximum number of moves the program will attempt. The paper uses `100000`. |
| Trace selection | `selected_traces` at the bottom | Which saved runs to show in the distance graph, written as `case_id:start_id`, such as `c10:A`. |

The `id` fields label the cases and starts. For a simple value change, you can leave those labels in place. If you rename or remove a case or start, update its entry in `selected_traces` too. Keep the commas, quotation marks and brackets that make the file valid JSON.

Run the copied settings and then graph the saved result:

```sh
.venv/bin/python run_experiment.py --config my-settings.json --run-id my-check
.venv/bin/python plot_results.py --run-id my-check
```

On Windows, use `.\.venv\Scripts\python.exe` instead of `.venv/bin/python`. The graphing script uses the settings recorded with `my-check`, so later edits to `my-settings.json` do not change that saved run's graphs.

For an independent input check, make one change in your copied file, explain what you expect it to affect, run it, and locate the result in the CSV. Then restore the copied setting and reproduce the original result yourself.

## Check the seven paper results

The paper uses the seven supplied cases, the Room 1 start, and L1 distance strictly below 0.001. A run that reaches the step limit is reported as `iteration_limit` with no convergence time.

| Crossing chance | Eigenvalue magnitude | Convergence time (steps) |
| ---: | ---: | ---: |
| 0.40 | 0.20 | 5 |
| 0.30 | 0.40 | 8 |
| 0.20 | 0.60 | 14 |
| 0.10 | 0.80 | 31 |
| 0.05 | 0.90 | 66 |
| 0.02 | 0.96 | 170 |
| 0.01 | 0.98 | 342 |

AI helped write and check the code and graphs. [Software record](docs/software_origin.json)
