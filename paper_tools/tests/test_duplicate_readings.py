"""Validation must not treat a duplicated extraction as an independent metric."""
from types import SimpleNamespace

from paper_tools.spec import MetricSpec
from paper_tools.spec_validation_tools import do_validate_metric


class Session:
    def __init__(self, second=None, first_log="run.log", second_log="run.log"):
        self.spec = SimpleNamespace(
            run_command="python evaluate.py",
            metrics={
                "before": MetricSpec("before", r"ACC: ([0-9.]+)", recorded=90, tolerance=1),
                "after": second or MetricSpec("after", r"ACC: ([0-9.]+)", recorded=90, tolerance=1),
            },
        )
        self.data = {"reproduced": {
            "before": {"value": 90, "log": first_log},
            "after": {"value": 90, "log": second_log},
        }, "validations": {}}
        self.saved = False

    def key(self, metric):
        return metric

    def save(self):
        self.saved = True


def test_duplicate_extraction_is_rejected():
    state = Session()
    result = do_validate_metric(state, "after")
    assert result["status"] == "ERROR"
    assert "before" in result["message"]
    assert not state.data["validations"]
    assert not state.saved


def test_separate_logs_are_independent():
    state = Session(second_log="defense.log")
    assert do_validate_metric(state, "after")["status"] == "PASS"
    assert state.saved


def test_separate_extraction_settings_are_independent():
    variants = [
        {"pattern": r"defended ACC: ([0-9.]+)"},
        {"after": "After defense"},
        {"occurrence": "first"},
        {"file": "defense.txt"},
        {"command": "python defense.py"},
    ]
    for settings in variants:
        fields = {"name": "after", "pattern": r"ACC: ([0-9.]+)", "recorded": 90, "tolerance": 1}
        fields.update(settings)
        assert do_validate_metric(Session(second=MetricSpec(**fields)), "after")["status"] == "PASS"


def test_missing_logs_do_not_imply_shared_provenance():
    assert do_validate_metric(Session(first_log=None, second_log=None), "after")["status"] == "PASS"


def test_metric_without_a_reproduced_value_is_not_a_duplicate():
    state = Session()
    del state.data["reproduced"]["before"]
    assert do_validate_metric(state, "after")["status"] == "PASS"


def test_unknown_and_unreproduced_metrics_keep_error_results():
    state = Session()
    assert do_validate_metric(state, "unknown")["status"] == "ERROR"
    del state.data["reproduced"]["after"]
    assert do_validate_metric(state, "after")["status"] == "ERROR"
