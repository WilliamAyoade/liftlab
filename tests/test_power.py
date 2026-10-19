"""Power calculator sanity checks."""

from __future__ import annotations

from liftlab.power import mde_binary, power_at_effect


def test_mde_shrinks_with_sample_size():
    small = mde_binary(5_000, 0.04)
    large = mde_binary(50_000, 0.04)
    assert large["mde_abs"] < small["mde_abs"]
    assert small["mde_abs"] > 0


def test_analytic_power_at_mde_near_80_percent():
    plan = mde_binary(20_000, 0.05, power=0.8)
    pwr = power_at_effect(20_000, 0.05, plan["mde_abs"])
    assert 0.78 <= pwr <= 0.82
