"""Shared portfolio metric policy identity for runtime and preregistration."""
from hashlib import sha256

from ...core.research_spec import BacktestPlan, EvaluatePlan
from ..artifacts.records import canonical, plain


def portfolio_metric_policy(leaf, backtest_policy=None):
    """Bind the exact accounting/session policy and normalized evaluator recipe."""
    if isinstance(leaf,BacktestPlan):
        if backtest_policy is None:
            raise ValueError("Explicit backtest policy required")
        return {"kind":"backtest-portfolio-reference","backtest_policy_sha256":backtest_policy.fingerprint(),
                "evaluators":plain(leaf.evaluators)}
    if isinstance(leaf,EvaluatePlan) and leaf.evidence_kind=="portfolio" and backtest_policy is None:
        return {"kind":"standalone-portfolio-reference","evaluators":plain(leaf.evaluators)}
    raise ValueError("Expected portfolio metric workflow")


def portfolio_metric_policy_sha256(leaf,backtest_policy=None):
    return sha256(canonical(portfolio_metric_policy(leaf,backtest_policy))).hexdigest()
