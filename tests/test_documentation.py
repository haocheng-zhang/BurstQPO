"""Guards against adding public APIs without updating the user guide."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import burstqpo
import burstqpo.algorithms as algorithms
import burstqpo.algorithms.peaks as peaks
import burstqpo.bayesian as bayesian
import burstqpo.bayesian.mcmc as bayesian_mcmc
import burstqpo.mean_model as mean_model
import burstqpo.models as models
import burstqpo.significance as significance
import burstqpo.significant as significant
import burstqpo.methods as methods
import burstqpo.visualization as visualization


ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "USER_GUIDE.md"

PUBLIC_MODULES = (
    burstqpo,
    algorithms,
    bayesian,
    models,
    significance,
    mean_model,
    significant,
    methods,
    bayesian_mcmc,
    peaks,
)

RESULT_CLASSES = (
    burstqpo.WWZResult,
    burstqpo.LombScargleResult,
    burstqpo.JurkevichResult,
    burstqpo.DCFResult,
    burstqpo.Z2nResult,
    burstqpo.HHTResult,
    burstqpo.MCMCResult,
    significance.LightCurveSimulationResult,
    significance.PeakSignificance,
    significance.SignificanceResult,
)


def _public_module_names():
    names = set()
    for module in PUBLIC_MODULES:
        declared = getattr(module, "__all__", None)
        if declared is not None:
            names.update(declared)
        else:
            names.update(
                name
                for name, value in vars(module).items()
                if not name.startswith("_")
                and (inspect.isfunction(value) or inspect.isclass(value))
                and getattr(value, "__module__", module.__name__) == module.__name__
            )
    names.update(
        name
        for name, value in vars(visualization).items()
        if name.startswith("plot_")
        and inspect.isfunction(value)
        and value.__module__ == visualization.__name__
    )
    return names


def _public_result_member_names():
    names = set()
    for result_class in RESULT_CLASSES:
        names.update(
            name
            for name in getattr(result_class, "__annotations__", {})
            if not name.startswith("_")
        )
        for name, value in vars(result_class).items():
            if name.startswith("_"):
                continue
            if (
                isinstance(value, (property, classmethod, staticmethod))
                or inspect.isfunction(value)
            ):
                names.add(name)
    return names


def test_every_public_api_name_is_in_the_user_guide():
    text = GUIDE.read_text(encoding="utf-8")
    required = _public_module_names() | _public_result_member_names()
    # Names may appear in a signature such as ``find_peaks(...)`` or in the
    # quick-index slash lists, so require a standalone occurrence rather than
    # only the exact inline-code spelling ``name``.
    missing = sorted(
        name
        for name in required
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text)
        is None
    )
    assert not missing, (
        "Public APIs missing from docs/USER_GUIDE.md: "
        + ", ".join(missing)
    )


def test_user_guide_contains_maintenance_contract_and_examples():
    text = GUIDE.read_text(encoding="utf-8")
    assert "## 目录" in text
    assert "## 19. 全部功能的分模块完整示例" in text
    assert "## 20. 文档同步维护规范" in text
    assert "同一个提交" in text
    assert "AGENTS.md" in text
