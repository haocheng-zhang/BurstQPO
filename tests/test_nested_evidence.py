import sys
import types

import numpy as np
import pytest

from burstqpo.bayesian.evidence import calculate_log_evidence
from burstqpo.results import NestedResult


def test_nested_map_uses_posterior_while_mle_uses_likelihood():
    result = NestedResult(
        raw_samples=np.array([[1.0], [2.0]]),
        raw_log_likelihood=np.array([-1.0, -0.2]),
        raw_log_weight=np.array([-2.0, -1.0]),
        posterior_samples=np.array([[1.0], [2.0]]),
        posterior_weights=np.array([0.5, 0.5]),
        log_evidence=-0.5,
        log_evidence_error=0.1,
        parameter_names=("x",),
        raw_log_prior=np.array([0.0, -3.0]),
    )
    assert result.map.x == pytest.approx(1.0)
    assert result.mle.x == pytest.approx(2.0)


def test_calculate_log_evidence_runs_nested_sampler(monkeypatch):
    class FakeNestedResult:
        logz = np.array([-12.0, -10.5])
        logzerr = np.array([0.8, 0.2])
        samples = np.array([[0.2, 0.3], [0.4, 0.5]])
        logl = np.array([-1.0, -0.5])
        logwt = np.array([-11.0, -10.6])

    class FakeSampler:
        def __init__(self, loglike, prior_transform, ndim, **kwargs):
            assert ndim == 2
            assert np.allclose(prior_transform([0.25, 0.75]), [0.25, 1.5])
            assert np.isfinite(loglike([0.2, 0.3]))
            self.results = FakeNestedResult()

        def run_nested(self, dlogz, print_progress, print_func=None):
            assert dlogz == pytest.approx(0.05)
            assert print_progress is True
            assert callable(print_func)

    fake_dynesty = types.SimpleNamespace(
        NestedSampler=FakeSampler,
        utils=types.SimpleNamespace(
            resample_equal=lambda samples, weights, rstate: samples.copy()
        ),
    )
    monkeypatch.setitem(sys.modules, "dynesty", fake_dynesty)
    logz, error, nested = calculate_log_evidence(
        [0.0, 1.0], [1.0, 2.0], [0.1, 0.1],
        lambda theta, time, counts, errors: -1.0,
        {},
        lambda unit: np.asarray(unit) * [1.0, 2.0],
        2,
        dlogz=0.05,
    )
    assert logz == pytest.approx(-10.5)
    assert error == pytest.approx(0.2)
    assert nested.logz[-1] == pytest.approx(-10.5)
