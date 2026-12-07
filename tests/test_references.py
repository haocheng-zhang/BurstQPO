import numpy as np

from burstqpo import Reference, cite_for, lsp, references_for, wwz
from burstqpo.algorithms.dcf import dcf, find_dcf_peaks
from burstqpo.results import DCFResult


def test_function_and_result_reference_apis_are_structured():
    assert isinstance(lsp.references()[0], Reference)
    assert lsp.refer_paper() == lsp.references()
    assert "@article{" in lsp.cite(style="bibtex")
    result = wwz(
        np.linspace(0, 5, 12), np.sin(np.linspace(0, 5, 12)), frequencies=[0.5]
    )
    assert result.reference_keys == ("foster1996",)
    assert result.references()[0].doi == "10.1086/118137"
    assert "Edelson" in cite_for("edelson1988")


def test_reference_keys_resolve_and_unknown_keys_fail():
    assert references_for(["lomb1976", "scargle1982"])[1].key == "scargle1982"
    try:
        references_for("missing")
    except KeyError:
        pass
    else:
        raise AssertionError("unknown reference key should fail")


def test_dcf_error_is_standard_error_of_mean():
    values = np.asarray([0.0, 1.0, 2.0, 3.0])
    normalized = (values - values.mean()) / values.std(ddof=1)
    dt = np.arange(4.0)[:, None] - np.arange(4.0)[None, :]
    pairs = (normalized[:, None] * normalized[None, :])[(dt >= -1.0) & (dt < 1.0)]
    result = dcf(np.arange(4.0), values, 1.0, 2.0, 1.0)
    expected = np.sqrt(
        np.sum((pairs - pairs.mean()) ** 2) / (len(pairs) * (len(pairs) - 1))
    )
    np.testing.assert_allclose(result.error[0], expected)


def test_dcf_peak_reports_consistent_fwhm_and_hwhm():
    grid = np.arange(5.0)
    result = DCFResult(
        grid, grid, grid, np.array([0.1, 0.6, 1.0, 0.7, 0.1]),
        np.ones(5), np.full(5, 3), 1.0, 1.0, 4.0,
    )
    peak = find_dcf_peaks(result, top_n=1, prominence=0.0)[0]
    assert peak["fwhm"] == 2.0
    assert peak["hwhm"] == 1.0
    assert peak["lag_err"] == peak["hwhm"]
