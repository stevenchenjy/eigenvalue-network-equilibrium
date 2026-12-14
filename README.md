# Four-room Markov chain

How does eigenvalue magnitude relate to convergence time in a four-room Markov chain?

[View experiment data](https://stevenchenjy.github.io/eigenvalue-network-equilibrium/#data)

## Run the experiment

With Python 3.13 installed, download and extract the repository ZIP. Open a terminal in the folder containing `run_experiment.py`.

The first two commands create a Python environment and install the project. The third runs all seven cases from Table 1. Each starts in Room 1. Only the crossing chance `c` changes.

**macOS / Linux**

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python run_experiment.py
```

**Windows (PowerShell)**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe run_experiment.py
```

Each move multiplies the row of room probabilities by the transition matrix. The program stops at the first step when the four absolute differences from 0.25 add up to less than 0.001.

Open the new folder under `outputs/data/` to see the results.

- `summary.csv` gives the eigenvalue magnitude and convergence time for each run.
- `traces.csv` gives the room probabilities and L1 distance at every step, starting at step 0.

## Plot a saved run

To include Matplotlib, change `install .` to `install ".[plot]"` in the second command above. Replace `RUN_ID` below with the ID printed by the experiment.

- **macOS / Linux** — `.venv/bin/python plot_results.py --run-id RUN_ID`
- **Windows** — `.\.venv\Scripts\python.exe plot_results.py --run-id RUN_ID`

This reads the saved data and writes both graphs to `outputs/figures/RUN_ID/`.

## Change the inputs

Edit [config.json](experiments/baseline/config.json), then run `run_experiment.py` again.

| Parameter | Setting | Meaning |
| --- | --- | --- |
| Crossing chance | `parameters.c` | Probability of switching groups |
| Starting distribution | `starts[].vector` | Initial probabilities for Rooms 1–4 |
| Cutoff | `epsilon` | Stop below this L1 distance |
| Step limit | `max_steps` | Maximum number of moves |
| Distance graph | `selected_traces` | Shows three runs by default. All seven are still saved. |

AI helped write and check the code and graphs. [Software record](docs/software_origin.json)
