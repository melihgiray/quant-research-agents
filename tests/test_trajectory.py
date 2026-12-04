from quant_research_agents.trajectory import matches_experiment


def test_backtest_cannot_start_before_successful_prerequisites():
    result = {"experiment_id": "example", "manifest": {"config": {"cost_bps": 20}}}

    def exchange(name, args, output):
        return [
            {"calls": [{"name": name, "args": args}], "responses": []},
            {"calls": [], "responses": [{"name": name, "response": output}]},
        ]

    search = exchange("search_methodology", {}, {"status": "ok", "documents": [{"id": "one"}]})
    history = exchange("list_experiments", {}, {"status": "ok", "experiments": []})
    run = exchange("run_backtest", {"cost_bps": 20}, {"status": "ok", **result})
    failed = exchange("run_backtest", {}, {"status": "invalid_experiment"})
    assert matches_experiment(search + failed + history + run, result)
    assert not matches_experiment(search + run[:1] + history + run[1:], result)
    assert not matches_experiment(search + history + run[:-1], result)
    assert not matches_experiment(search + history + run, {**result, "experiment_id": "wrong"})


def test_cited_document_must_match_retrieved_version():
    exp = {"experiment_id": "id", "manifest": {"config": {}}}
    doc = {"id": "note", "content_sha256": "a"}
    events = []
    for name, data in [
        ("search_methodology", {"documents": [doc]}),
        ("list_experiments", {"experiments": []}),
        ("run_backtest", exp),
    ]:
        events.extend(
            [
                {"calls": [{"name": name, "args": {}}], "responses": []},
                {"calls": [], "responses": [{"name": name, "response": {"status": "ok", **data}}]},
            ]
        )
    assert matches_experiment(events, exp, [doc])
    assert not matches_experiment(events, exp, [{**doc, "content_sha256": "b"}])
