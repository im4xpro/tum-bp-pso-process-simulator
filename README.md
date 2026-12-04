# bpsim - Business Process Simulator

This is our submission for the course Business Process Prediction, Simulation and Optimization at the TUM Chair of Information Systems and Business Process Management. It takes a BPMN process model and the BPIC2017 event log as input and simulates the process, producing a synthetic event log.

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Put the input files into `input/` (it is gitignored):

```
input/final_model_annotated_manual.bpmn
input/bpic2017.csv
```

## Run

```bash
python -m bpsim --cases 100                           # as fast as possible
python -m bpsim --start 2026-01-05T08:00 --speed 60   # 1 simulated minute per real second
```

The log is written to `output/log.csv` while the simulation runs, and to `output/log.xes` at the end.
Ctrl-C stops new cases and lets the open ones finish. `python -m bpsim --help` lists all options.

## Tests

```bash
pytest
```

The tests use `tests/data/` and don't need `input/`. They also run on GitHub for every push.
