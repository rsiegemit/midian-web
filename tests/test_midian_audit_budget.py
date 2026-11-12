"""midian{audit_budget: inside}: verification is bought only with what level 0 and its audits left, so the whole build,
audits included, stays within n*K*b; the default ("extra", as published) is not stored in params."""
import pytest

from midian.budget import Budget
from midian.methods.midian import Midian
from midian.world import World


def build_probes(n, b, beta, **kw):
    w = World(n, 16, "specialist", beta, seed=1, liar_select="low_skill_first")
    m = Midian(**kw)
    before = w.ledger.snapshot()
    m.build(w.view(m.needs), Budget(b))
    return w.ledger.diff(before)["probes"], m


@pytest.mark.parametrize("n", [1000, 1234])
@pytest.mark.parametrize("b", [2, 3, 5])
@pytest.mark.parametrize("beta", [0.0, 0.5])
def test_inside_build_within_budget(n, b, beta):
    probes, m = build_probes(n, b, beta, audit_budget="inside")
    assert probes <= n * 16 * b and m.e >= 1                     # audits paid, verification still funded


def test_default_params_unchanged():
    assert Midian().params == Midian(audit_budget="extra").params and "audit_budget" not in Midian().params
    assert Midian(audit_budget="inside").params["audit_budget"] == "inside"


def test_value_errors():
    with pytest.raises(ValueError):
        Midian(audit_budget="bogus")
    with pytest.raises(ValueError):
        Midian(audit_budget="inside", verify=False)              # no verification slack to pay audits from
    with pytest.raises(ValueError):
        build_probes(100, 1, 0.0, audit_budget="inside")         # b = 1: level 0's audits alone overspend
