from xml.etree import ElementTree

from evalarena.benchmarking.agent_benchmark import write_agent_reports


def test_svg_benchmark_export(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "evalarena.benchmarking.agent_benchmark.save_agent_experiments",
        lambda *args: [],
    )

    report = {
        "leaderboard": [{
            "agent": "Test & Model",
            "runs": 2,
            "success_rate": 0.5,
            "mean_score": 0.5,
            "latency_ms": {"p50": 10, "p95": 25, "p99": 30},
        }],
        "trials": [],
    }

    outputs = write_agent_reports(report, tmp_path)
    chart = outputs["chart"]

    assert chart.suffix == ".svg"
    root = ElementTree.parse(chart).getroot()
    labels = list(root.itertext())

    assert "Test & Model" in labels
    assert "50.0%" in labels
    assert "25.00" in labels
