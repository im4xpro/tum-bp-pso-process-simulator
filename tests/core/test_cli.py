import pandas as pd

from bpsim.__main__ import main


def input_args(inputs):
    return ["--bpmn", str(inputs.bpmn_path), "--log", str(inputs.event_log_path)]


def test_cli_writes_csv_and_xes_from_the_start_time(inputs, tmp_path):
    out = tmp_path / "log"
    main(input_args(inputs) + ["--start", "2026-03-02T09:00", "--cases", "5", "--out", str(out)])
    log = pd.read_csv(out.with_suffix(".csv"))
    assert log["case:concept:name"].nunique() == 5
    assert log["time:timestamp"].min() >= "2026-03-02T09:00"
    assert out.with_suffix(".xes").stat().st_size > 0


def test_cli_accepts_a_speed(inputs, tmp_path):
    main(input_args(inputs) + ["--speed", "1e9", "--cases", "2", "--out", str(tmp_path / "log")])
