import pytest

from quant_research_agents.data import demo_prices
from quant_research_agents.datasets import inspect_dataset, load_price_csv


@pytest.fixture
def csv_file(tmp_path):
    path = tmp_path / "prices.csv"
    demo_prices().to_csv(path, index_label="date")
    return path


def test_csv_roundtrip_is_explicit_and_complete(csv_file):
    result = inspect_dataset(csv_file)
    assert result["observations"] == 1000
    assert len(result["assets"]) == 6
    assert load_price_csv(csv_file).shape == (1000, 6)


@pytest.mark.parametrize(
    "change", ["duplicate", "missing", "negative", "intraday", "unordered", "wide", "nan"]
)
def test_csv_contract_fails_before_import(csv_file, change):
    lines = csv_file.read_text().splitlines()
    if change == "duplicate":
        lines[0] = lines[0].replace("SYN_2", "SYN_1")
    elif change in {"missing", "negative", "nan"}:
        row = lines[1].split(",")
        row[1] = {"missing": "", "negative": "-1", "nan": "NaN"}[change]
        lines[1] = ",".join(row)
    elif change == "intraday":
        lines[1] = lines[1].replace("2020-01-02", "2020-01-02T12:00:00")
    elif change == "unordered":
        lines[1], lines[2] = lines[2], lines[1]
    else:
        lines[1] += ",100"
    csv_file.write_text("\n".join(lines))
    with pytest.raises(ValueError):
        load_price_csv(csv_file)
