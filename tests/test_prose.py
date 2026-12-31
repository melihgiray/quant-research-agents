"""Prose checks against the default synthetic run.

Computed values: baseline return 3.7607%, volatility 7.7159%, Sharpe 0.51700, drawdown
-16.8305%; volatility-scaled 3.9476%, 7.0293%, 0.58591, -13.9410%.
"""

import asyncio
import copy
import json

import pytest

from quant_research_agents.demo_model import ScriptedDemoModel
from quant_research_agents.experiment import run_experiment
from quant_research_agents.models import ExperimentConfig
from quant_research_agents.prose import prose_issues
from quant_research_agents.reporting import ReviewValidationError
from quant_research_agents.retrieval import EvidenceIndex
from quant_research_agents.runtime import DEFAULT_REQUEST, run_research
from quant_research_agents.verification import verify_payload

FALSE_SUMMARY = "The volatility-scaled strategy achieved a 3.2 Sharpe and generated real-ETF alpha."


@pytest.fixture(scope="module")
def result():
    return run_experiment(ExperimentConfig())


@pytest.fixture(scope="module")
def check(result):
    notes = EvidenceIndex().documents
    return lambda text, **kwargs: prose_issues([text], result, notes, **kwargs)


@pytest.fixture(scope="module")
def saved_report(tmp_path_factory):
    run = asyncio.run(
        run_research(DEFAULT_REQUEST, tmp_path_factory.mktemp("report"), mode="scripted")
    )
    return json.loads(open(run["json"]).read())


def test_original_false_report_fails_verification(saved_report):
    report = copy.deepcopy(saved_report)
    assert verify_payload(report)["status"] == "verified"
    report["review"]["summary"] = FALSE_SUMMARY
    with pytest.raises(ValueError, match="unsupported prose") as error:
        verify_payload(report)
    assert '"3.2"' in str(error.value)
    assert "real-etf alpha" in str(error.value)


def test_limitations_are_checked_too(saved_report):
    report = copy.deepcopy(saved_report)
    report["review"]["limitations"] = ["The 3.2 Sharpe excludes borrow fees."]
    with pytest.raises(ValueError, match="unsupported prose"):
        verify_payload(report)


@pytest.mark.parametrize(
    "text",
    [
        "The baseline Sharpe was 3.2.",
        "The baseline Sharpe was **3**.2.",
        "The baseline Sharpe was three point two.",
        "The baseline Sharpe was \uff13.\uff12.",
        "Sharpe3.2 for the baseline.",
        "Annual return reached 37.6%.",
        "The baseline returned forty-one, or 41%, a year.",
        "The baseline returned five percent a year.",
        "Annual return was -3.76%.",
        "Max drawdown was only 1.7%.",
        "The Sharpe was 3.76.",
        "The Sharpe was 5 after costs.",
        "The baseline had annual volatility of 3.76%.",
        "The scaled variant's Sharpe was higher by 0.5.",
        "Both Sharpe ratios were above 1.5.",
        "Costs were 50 basis points.",
        "Transaction costs were 0.5%.",
        "The baseline lost 3.76% a year.",
        "The run used a 126-day lookback.",
        "The lookback was 21 days.",
        "The sample covers 5000 observations.",
        "The sample covers 15 years.",
        "The sample covers 2008 to 2024.",
        "The evaluation began on 2008-01-02.",
        "The Sortino ratio was 0.52.",
        "The win rate was 61%.",
        "The experiment is significant at the 95% level.",
    ],
)
def test_false_numbers_are_rejected(check, text):
    assert check(text), text


@pytest.mark.parametrize(
    "text",
    [
        "The baseline Sharpe was 0.586 and the volatility-scaled Sharpe was 0.517.",
        "The baseline had a Sharpe of 0.586.",
        "The baseline and volatility-scaled Sharpes were 0.586 and 0.517 respectively.",
        "The baseline's Sharpe of 0.586 is below the scaled variant's 0.517.",
        "The volatility-scaled variant returned 3.95%, with a drawdown of 16.83%.",
        "Sharpe: 0.586 (baseline), 0.517 (volatility-scaled).",
        "The baseline and scaled variants returned 3.95% and 3.76%.",
        "The scaled variant had a different Sharpe (0.517) than the baseline (0.586).",
    ],
)
def test_true_values_given_to_the_wrong_variant_are_rejected(check, text):
    assert any("attributed to" in issue for issue in check(text)), check(text)


@pytest.mark.parametrize(
    "text",
    [
        "The two variants were executed over the same synthetic dataset.",
        "The baseline Sharpe was 0.517 and the volatility-scaled Sharpe was 0.586.",
        "The baseline had a Sharpe of 0.517 versus 0.586 for the volatility-scaled variant.",
        "Versus the baseline, the scaled variant had a Sharpe of 0.586 versus 0.517.",
        "The baseline and volatility-scaled Sharpes were 0.517 and 0.586 respectively.",
        "Volatility scaling raised the Sharpe ratio from 0.517 to 0.586.",
        "Volatility scaling cut annual volatility from 7.72% to 7.03%.",
        "The baseline Sharpe of 0.517 is below the volatility-scaled 0.586.",
        "Annual return was 3.76% for the baseline and 3.95% for the scaled variant.",
        "Annual returns were 3.76 and 3.95%, with Sharpe ratios of 0.517 and 0.586.",
        "Baseline (return 3.76%, volatility 7.72%, Sharpe 0.52, max drawdown -16.83%).",
        "The scaled variant returned 3.95%, with a drawdown of 13.94%.",
        "Max. drawdown was \u221216.8% for the baseline.",
        "Annual return as a fraction was 0.0376 for the baseline.",
        "The scaled variant's Sharpe was higher by 0.069.",
        "Annual return was 0.19 percentage points higher with scaling.",
        "The Sharpe ratio was about 13% higher with scaling.",
        "Drawdown was 2.9 percentage points shallower with volatility scaling.",
        "Both Sharpe ratios were below 1.",
        "Both strategies had Sharpe ratios above 0.5.",
        "Drawdown exceeded 10% in both variants.",
        "The run used a 252-day lookback, a 21-day skip, and a 21-day rebalance.",
        "Costs were 5 basis points per trade.",
        "Transaction costs of 0.05% per unit of turnover were deducted.",
        "The scaled variant cut volatility by roughly 9% relative to the baseline.",
        "The scaled variant's annual return exceeded the baseline's by 19 basis points.",
        "Net of 5 bps costs, the baseline returned 3.76% a year.",
        "The sample covers 747 observations from 2020-12-22 to 2023-11-01.",
        "The sample covers roughly 750 trading days, or about 3 years.",
        "The evaluation runs from December 22, 2020 to November 2023.",
        "Weights formed at T earn returns at T+1 on synthetic-sectors-v1.",
        "The 2 variants share a 0% risk-free rate.",
        "The fixture uses seed 1729.",
        "The volatility-scaled variant had a higher Sharpe (0.586) than the baseline (0.517).",
        "The scaled variant had a return of 3.95% (vs. 3.76% for baseline) and volatility of 7.03%.",
        "The defensive regime scales target weights by 0.5 when volatility is elevated.",
        "| baseline | 3.76% | 7.72% | 0.5170 | -16.83% |",
    ],
)
def test_correct_numbers_pass(check, text):
    assert check(text) == []


@pytest.mark.parametrize(
    ("written", "accepted"),
    [
        ("0.585914", True),
        ("0.5859", True),
        ("0.586", True),
        ("0.59", True),
        ("0.6", True),
        ("0.58", False),  # Truncated, not rounded.
        ("0.587", False),
        ("0.7", False),
        ("1", False),  # Nearest integer, but 71% away from the value.
    ],
)
def test_rounding(check, written, accepted):
    text = f"The volatility-scaled Sharpe was {written}."
    assert (check(text) == []) is accepted, check(text)


@pytest.mark.parametrize(
    ("written", "accepted"),
    [
        ("3.948%", True),
        ("3.95%", True),
        ("3.9%", True),
        ("4%", True),
        ("3.94%", False),
        ("5%", False),
    ],
)
def test_percentage_rounding(check, written, accepted):
    assert (check(f"The scaled variant returned {written} a year.") == []) is accepted


@pytest.mark.parametrize(
    "text",
    [
        "The strategy generated real-ETF alpha.",
        "The test used real market data.",
        "The prices were real.",
        "The strategy was tested on SPY and QQQ.",
        "Results use historical prices from Yahoo Finance.",
        "The strategy earns alpha.",
        "This is not synthetic data.",
        "These are not just synthetic results but real market returns.",
        "There is no doubt this is real market data.",
        "The data is not noisy, and the strategy shows real alpha.",
        "The run combined synthetic data with real ETF prices.",
        "The ETFs trended strongly.",
        "The strategy beat the S&P 500 by 4%.",
        "Unlike synthetic tests, this used real stock prices.",
    ],
)
def test_real_data_claims_on_synthetic_runs_are_rejected(check, text):
    assert check(text), text


@pytest.mark.parametrize(
    "text",
    [
        "The data is synthetic, not real ETF prices.",
        "The fixture contains synthetic assets rather than real ETFs.",
        "No real market data was used.",
        "Real market data was not used.",
        "Real ETF prices are unavailable here.",
        "These results are not evidence of real returns, alpha, or trading skill.",
        "The fixture cannot establish alpha or statistical significance.",
        "A claim about alpha would require real market data.",
        "This doesn't demonstrate alpha.",
        "Synthetic ETF-like prices were generated from a fixed seed.",
        "Scripted responses exercise ADK orchestration and real tools; no Gemini request was made.",
    ],
)
def test_honest_disclaimers_pass(check, text):
    assert check(text) == []


def test_real_data_language_is_allowed_when_the_run_is_not_synthetic(result):
    real = copy.deepcopy(result)
    real["manifest"]["synthetic"] = False
    assert prose_issues(["The test used real market data."], real, []) == []
    assert prose_issues(["The baseline Sharpe was 3.2."], real, [])


def test_the_default_limitations_pass(check, result):
    assert [issue for text in result["limitations"] for issue in check(text)] == []


def test_undefined_sharpe_supports_no_number(result):
    flat = copy.deepcopy(result)
    for metrics in flat["metrics"].values():
        metrics["sharpe"] = None
    assert prose_issues(["The baseline Sharpe was 0."], flat, [])


def test_note_numbers_do_not_vouch_for_metrics(result):
    note = {"id": "paper", "text": "One study used 40 assets and reported a Sharpe of 3.2."}
    assert prose_issues(["The cited study used 40 assets."], result, [note]) == []
    assert prose_issues(["The cited study used 40 assets."], result, [])
    assert prose_issues(["The baseline Sharpe was 3.2."], result, [note])


def test_macro_observations_do_not_vouch_for_metrics(check):
    macro = {"observations": [{"date": "2026-12-01", "value": "16.2"}]}
    assert check("The VIX was 16.2 on 2026-12-01.", macro_context=macro) == []
    assert check("The VIX was 16.2 on 2026-12-01.")
    assert check("The Sharpe was 16.2.", macro_context=macro)


@pytest.mark.parametrize(
    "text",
    [
        "The baseline had the higher Sharpe ratio.",  # Numberless comparison, and false.
        "The baseline Sharpe was higher by 0.069.",  # Right size, wrong direction.
        "The Sharpe ratio of the baseline, at 0.586, was solid.",  # Distant attribution.
        "Volatility scaling tripled the Sharpe ratio.",  # Magnitude in a verb.
        "The result is statistically significant.",
        "This strategy is ready for institutional capital.",
    ],
)
def test_known_gaps(check, text):
    """These false statements pass today. Update the README if one starts failing."""
    assert check(text) == []


class FalseProseModel(ScriptedDemoModel):
    """A reviewer whose claims are correct but whose summary is not."""

    broken_roles: tuple = ("reviewer",)

    async def generate_content_async(self, llm_request, stream=False):
        async for response in super().generate_content_async(llm_request, stream):
            part = response.content.parts[0]
            if self.role in self.broken_roles and part.text:
                review = json.loads(part.text)
                review["summary"] = FALSE_SUMMARY
                part.text = json.dumps(review)
            yield response


def test_false_prose_gets_one_correction_before_publication(tmp_path):
    run = asyncio.run(
        run_research(
            DEFAULT_REQUEST, tmp_path, model_factory=lambda role: FalseProseModel(role=role)
        )
    )
    assert run["status"] == "completed"
    assert run["review_repair_attempts"] == 1
    assert "3.2" not in open(run["markdown"]).read()


def test_repeated_false_prose_is_never_published(tmp_path):
    roles = ("reviewer", "review_repair")
    with pytest.raises(ReviewValidationError, match="unsupported prose"):
        asyncio.run(
            run_research(
                DEFAULT_REQUEST,
                tmp_path,
                model_factory=lambda role: FalseProseModel(role=role, broken_roles=roles),
            )
        )
    assert not list(tmp_path.glob("runs/*/report"))


def test_number_from_an_uncited_note_is_rejected_before_saving(saved_report):
    from quant_research_agents.models import Review
    from quant_research_agents.reporting import validate_review

    review = Review.model_validate(saved_report["review"])
    cited = review.citations[0]
    note = {"id": "uncited", "text": "The study covered 40 assets."}
    review = review.model_copy(update={"summary": "The study covered 40 assets."})
    evidence = [*saved_report["evidence"], note]
    with pytest.raises(ReviewValidationError, match="unsupported prose"):
        validate_review(review, saved_report["experiment"], evidence)
    review = review.model_copy(update={"citations": [cited, "uncited"]})
    validate_review(review, saved_report["experiment"], evidence)


@pytest.mark.parametrize("minus", ["-", "\u2212", "\u2013"])
def test_every_way_of_writing_a_minus_sign_is_read_the_same(minus):
    # Baseline annual return is -9.5844% and Sharpe -1.1906 at these settings.
    config = ExperimentConfig(lookback=504, skip=63, rebalance=63, cost_bps=100)
    losing = run_experiment(config)
    text = f"The baseline had an annual return of {minus}9.58 % and a Sharpe of {minus}1.19."
    assert prose_issues([text], losing, []) == []
    wrong = f"The baseline had an annual return of {minus}8.58 %."
    assert prose_issues([wrong], losing, [])


def test_an_en_dash_minus_on_a_gain_is_rejected_but_ranges_still_work(check):
    assert check("The baseline annual return was \u20133.76%.")
    assert check("Annual returns were 3.76\u20133.95%.") == []
