"""FilterWorker tests — short simulation runs and signal sequencing."""

from __future__ import annotations


def test_simulation_run_succeeds(qtbot):
    from awesomepkf.gui.workers.filter_worker import FilterJob, FilterWorker

    job = FilterJob(
        filter_name="pkf",
        model_name="model_x1_y1_AQ_classic",
        mode="simulation",
        n_steps=20,
        seed=0,
    )
    worker = FilterWorker(job)

    captured: list[dict] = []
    worker.finished.connect(captured.append)

    with qtbot.waitSignal(worker.finished, timeout=15_000):
        worker.run()

    assert len(captured) == 1
    payload = captured[0]
    assert "history" in payload and "metrics" in payload
    assert len(payload["history"]) >= 1
    # NEES / MSE should be finite numbers.
    metrics = payload["metrics"]
    assert metrics["mse_total"] is not None
    assert metrics["mse_total"] >= 0


def test_invalid_filter_raises_via_failed_signal(qtbot):
    from awesomepkf.gui.workers.filter_worker import FilterJob, FilterWorker

    job = FilterJob(
        filter_name="not_a_filter",
        model_name="model_x1_y1_AQ_classic",
        mode="simulation",
        n_steps=10,
        seed=0,
    )
    worker = FilterWorker(job)

    failed_payload: list[Exception] = []
    worker.failed.connect(failed_payload.append)

    with qtbot.waitSignal(worker.failed, timeout=10_000):
        worker.run()

    assert len(failed_payload) == 1
    assert isinstance(failed_payload[0], Exception)


def test_overrides_propagate_to_param(qtbot):
    """Numeric overrides must reach ``runner.param`` after construction."""
    from awesomepkf.gui.workers.filter_worker import FilterJob, FilterWorker

    job = FilterJob(
        filter_name="upkf",
        model_name="model_x1_y1_pairwise",
        mode="simulation",
        n_steps=10,
        seed=0,
        sigma_set="wan2000",
        overrides={"alpha": 0.42},
    )
    worker = FilterWorker(job)

    captured: list[dict] = []
    worker.finished.connect(captured.append)
    with qtbot.waitSignal(worker.finished, timeout=15_000):
        worker.run()

    assert len(captured) == 1
    param = captured[0]["param"]
    assert getattr(param, "alpha", None) == 0.42


def test_particle_filter_reports_no_nis(qtbot):
    """PF stores an innovation at k=0 only: NIS must be "na", not a fake 0."""
    from awesomepkf.gui.workers.filter_worker import FilterJob, FilterWorker

    job = FilterJob(filter_name="pf", model_name="model_x1_y1_GordonTI_classic",
                    mode="simulation", n_steps=20, seed=0, n_particles=100)
    worker = FilterWorker(job)
    captured: list[dict] = []
    worker.finished.connect(captured.append)
    worker.run()
    assert captured[0]["metrics"]["mse_total"] is not None
    assert captured[0]["metrics"]["nis_mean"] == "na"   # shown as "—"


def test_cancel_still_emits_finished(qtbot):
    """A cancelled worker must emit a terminal signal so the tab frees its thread."""
    from awesomepkf.gui.workers.filter_worker import FilterJob, FilterWorker

    job = FilterJob(filter_name="pkf", model_name="model_x1_y1_AQ_classic",
                    mode="simulation", n_steps=10, seed=0)
    worker = FilterWorker(job)
    worker.cancel()
    captured: list[dict] = []
    worker.finished.connect(captured.append)
    worker.run()
    assert captured == [{"cancelled": True}]


def test_filter_and_smoother_share_one_forward_pass(monkeypatch):
    """The smoother used to run the filter a second time on the same data."""
    from awesomepkf.classes.linear_pkf import Linear_PKF
    from awesomepkf.gui.workers.filter_worker import FilterJob, FilterWorker

    calls = []
    original = Linear_PKF.process_filter

    def counted(self, *args, **kwargs):
        calls.append(type(self).__name__)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Linear_PKF, "process_filter", counted)
    job = {"filter_name": "pkf", "model_name": "model_x1_y1_AQ_pairwise", "mode": "simulation", "n_steps": 30, "seed": 0}
    both = FilterWorker(FilterJob(**job, smoother=True)).execute()
    assert calls == ["Linear_PKS"] and both["smoother_used"]
    alone = FilterWorker(FilterJob(**job)).execute()
    assert both["metrics"] == alone["metrics"]
