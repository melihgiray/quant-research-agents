from copy import deepcopy

import pytest

from quant_research_agents.experiment import run_experiment
from quant_research_agents.integrity import validate_result
from quant_research_agents.models import ExperimentConfig


@pytest.fixture(scope="module")
def result():
    return run_experiment(ExperimentConfig())


def test_valid_result_recomputes_metrics(result):
    assert validate_result(result) == result["metrics"]


@pytest.mark.parametrize(
    "change", ["identity", "date", "gross", "turnover", "metric", "variant", "extra"]
)
def test_corrupt_results_fail_closed(result, change):
    broken = deepcopy(result)
    if change == "identity":
        broken["manifest"]["data_sha256"] = "0" * 64
    elif change == "date":
        broken["series"]["baseline"][1]["date"] = broken["series"]["baseline"][0]["date"]
    elif change in {"gross", "turnover"}:
        broken["series"]["baseline"][0][change] += 1
    elif change == "metric":
        broken["metrics"]["baseline"]["sharpe"] += 1
    elif change == "variant":
        del broken["series"]["baseline"]
    else:
        broken["unexpected"] = True
    with pytest.raises(ValueError):
        validate_result(broken)
