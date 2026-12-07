# Four rooms

[Open the graphs and run the experiments](https://stevenchenjy.github.io/eigenvalue-network-equilibrium/)

The paper compares seven crossing chances in the same four-room model. Every run starts in Room 1 and uses the first step with L1 distance below 0.001. The graph compares the step counts predicted from the eigenvalue magnitude with the step counts from the simulation.

The site also has an interactive panel for exploring other starts. Download the seven-run summary or the full trajectories. In the trajectory CSV, `crossing` identifies the paper runs and `start` identifies the four extra examples at `c = 0.10`.

## Run in Python

With Python 3.13, open a terminal in this folder.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python run_experiment.py --experiment four-rooms
```

On Windows, use `py -3.13 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1`.

The terminal prints where to find the run report, graphs, and CSVs in `outputs/`. For the extra starting distributions, use `python run_experiment.py --experiment different-starts`. Running the command with no options runs both sets. Use `--help` for the full options.

AI helped write and check the code and graphs. Check with the instructor before using generated results in assessed work. [Software record](docs/software_origin.json)
