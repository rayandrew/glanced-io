import gzip
import tomllib

import numpy as np
import pytest
from traces import write_trace

from glanced_io.analysis.fit import FAMILIES, fit, fit_run, to_toml
from glanced_io.analysis.metrics import Metrics, fidelity, measure
from glanced_io.analysis.traces import TraceError, host_names, summarize

SECOND = 1_000_000


def test_events_are_counted_and_timed(tmp_path):
    write_trace(tmp_path, [("pread", 10000, 1000), ("pread", 20000, 3000), ("open", 30000, 500)])
    rows = [line.split() for line in summarize(tmp_path).splitlines()[1:]]
    assert rows == [["pread", "2", "0.004", "2.000"], ["open", "1", "0.001", "0.500"]]


def test_a_folder_without_traces_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="trace files"):
        summarize(tmp_path)


def test_host_names(tmp_path):
    for pid, host in enumerate(["node1", "node1", "node2"]):
        write_trace(tmp_path, [("open", 1, 1)], host, pid)
    assert host_names(tmp_path) == {"node1", "node2"}


def test_broken_traces_do_not_hide_the_other_nodes(tmp_path):
    write_trace(tmp_path, [("open", 1, 1)], "node1")
    (tmp_path / "cut.pfw.gz").write_bytes(gzip.compress(b"[" * 100_000)[:40])
    (tmp_path / "empty.pfw.gz").touch()
    assert host_names(tmp_path) == {"node1"}


@pytest.mark.parametrize("epoch", ["epoch", "epoch.block"])
def test_metrics_are_means_over_the_epochs_of_all_ranks(tmp_path, epoch):
    for pid in (1, 2):
        write_trace(
            tmp_path,
            [
                ("pread", 0, 10, 999),  # Before the first epoch, so it does not count.
                (epoch, 1 * SECOND, 2 * SECOND),
                ("compute", 1 * SECOND + 5, 10),
                ("pread", 1 * SECOND + 10, 10, 4_000_000),
                ("pread", 2 * SECOND + 10, 10, 6_000_000),
                ("pread", 2 * SECOND + 20, 10, -1),
                (epoch, 10 * SECOND, 1 * SECOND),
                ("compute", 10 * SECOND + 5, 10),
                ("read", 10 * SECOND + 10, 10, 1_000_000),
                ("read", 10 * SECOND + 500_010, 10, 1_000_000),
            ],
            pid=pid,
        )
    metrics = measure(tmp_path)
    assert metrics.throughput == pytest.approx((1 + 2) / 2)
    assert metrics.bandwidth == pytest.approx((20 + 8) / 2)


def test_reads_at_one_moment_have_no_bandwidth(tmp_path):
    write_trace(tmp_path, [("epoch", 1, 100), ("compute", 2, 1), ("read", 5, 1, 9), ("read", 5, 1, 9)])
    assert measure(tmp_path).bandwidth == 0


def test_metrics_need_an_epoch(tmp_path):
    write_trace(tmp_path, [("pread", 1, 1, 1)])
    with pytest.raises(TraceError, match="no epochs"):
        measure(tmp_path)


def test_fidelity_is_the_mean_accuracy_of_both_metrics():
    assert fidelity(Metrics(90, 220), Metrics(100, 200)) == pytest.approx(90)
    assert fidelity(Metrics(100, 0), Metrics(100, 0)) == 100
    assert fidelity(Metrics(100, 5), Metrics(100, 0)) == 50


def test_small_values_survive_the_proxy_settings():
    text = to_toml({"computation_time": {"type": "normal", "mean": 1e-6, "stdev": 1e-12}})
    assert tomllib.loads(text)["proxy"]["computation_time"]["stdev"] == 1e-12


def test_fit_finds_a_mixture_and_writes_it_as_proxy_settings():
    pytest.importorskip("dlio_benchmark")
    rng = np.random.default_rng(1)
    times = np.concatenate([rng.lognormal(-1.0, 0.05, 6000), rng.lognormal(1.0, 0.1, 2000)])
    found = tomllib.loads(to_toml({"computation_time": fit(times)}))["proxy"]["computation_time"]
    assert found["type"] == "mixture"
    assert sorted(item["weight"] for item in found["components"]) == pytest.approx([0.25, 0.75], abs=0.01)
    assert found["max_bound"] >= np.percentile(times, 90)


@pytest.mark.parametrize(
    ("name", "draw", "expected"),
    [
        ("normal", lambda rng: rng.normal(5, 0.5, 5000), {"mean": 5, "stdev": 0.5}),
        ("lognormal", lambda rng: rng.lognormal(0, 0.5, 5000), {"mean": 0, "sigma": 0.5}),
        ("exponential", lambda rng: rng.exponential(2, 5000), {"scale": 2}),
        ("gamma", lambda rng: rng.gamma(3, 2, 5000), {"shape": 3, "scale": 2}),
        ("weibull", lambda rng: 3 * rng.weibull(4, 5000), {"shape": 4, "scale": 3}),
    ],
)
def test_fit_recovers_one_distribution(name, draw, expected):
    pytest.importorskip("dlio_benchmark")
    found = fit(draw(np.random.default_rng(3)))
    assert found["type"] == name
    assert {key: found[key] for key in expected} == pytest.approx(expected, rel=0.1, abs=0.03)


@pytest.mark.parametrize("far", [0.002, 1.0, 1000.0])
def test_fit_of_constant_step_times(far):
    pytest.importorskip("dlio_benchmark")
    found = fit(np.array([0.001] * 100 + [far] * 100))
    assert [item["weight"] for item in found["components"]] == pytest.approx([0.5, 0.5])


def test_fit_needs_a_training_run(tmp_path):
    write_trace(tmp_path, [("pread", 1, 1, 1)])
    with pytest.raises(TraceError, match=r"no 'fetch.block' events"):
        fit_run(tmp_path)


def test_fit_does_not_depend_on_the_order_of_the_events():
    pytest.importorskip("dlio_benchmark")
    rng = np.random.default_rng(5)
    times = rng.lognormal(0, 0.5, 30_000)
    assert fit(times) == fit(rng.permutation(times))


def test_points_outside_a_component_do_not_change_its_shape():
    times = 0.01 * np.random.default_rng(2).weibull(200, 200)
    alone = FAMILIES["weibull"].estimate(times, np.ones(200))
    weights = np.repeat([1.0, 0.0], 200)
    with_others = FAMILIES["weibull"].estimate(np.append(times, np.full(200, 10.0)), weights)
    assert with_others == pytest.approx(alone)
    assert alone["shape"] == pytest.approx(200, rel=0.15)
