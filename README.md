# Four rooms

[Open the graphs and run the experiments](https://stevenchenjy.github.io/eigenvalue-network-equilibrium/)

Change the chance of moving between two groups of rooms, then see what happens when you keep the rules and change where the probability starts.

## Run in Python

With Python 3.13, open a terminal in this folder.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python run_experiment.py
```

On Windows, use `py -3.13 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1`.

The terminal prints where to find the results. The two runs save graphs and a CSV of every step in `outputs/`. In `run_experiment.py`, use `--help` to see the options.

[AI assistance and origin](ACADEMIC_INTEGRITY.md)
