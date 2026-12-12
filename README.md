# Four-room Markov chain

How does eigenvalue magnitude relate to convergence time in a four-room Markov chain?

[View experiment data](https://stevenchenjy.github.io/eigenvalue-network-equilibrium/#data)

## Run the experiment

With Python 3.13 installed, download and extract the repository ZIP. Open a terminal in the folder containing `run_experiment.py`.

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

The script reproduces Table 1 and saves `summary.csv` and `traces.csv` in a new folder under `outputs/data/`.

## Change the inputs

Edit [config.json](experiments/baseline/config.json), then rerun the last command for your system.

| Parameter | Setting | Meaning |
| --- | --- | --- |
| Crossing chance | `parameters.c` | Probability of switching groups |
| Starting distribution | `starts[].vector` | Initial probabilities for Rooms 1–4 |
| Cutoff | `epsilon` | Stop below this L1 distance |
| Step limit | `max_steps` | Maximum number of moves |

AI helped write and check the code and graphs. [Software record](docs/software_origin.json)
