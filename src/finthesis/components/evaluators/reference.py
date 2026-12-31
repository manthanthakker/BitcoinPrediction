"""Reference metrics over settled forecasts and simulated portfolio evidence.

Forecast evaluators require exact one-to-one matching of (asset, decision
instant, target end). No inner join, imputation, or implicit quantile
selection. The caller must supply a single task/horizon cohort; the engine
will record and enforce the cohort's task and provenance in later milestones.

Portfolio inputs are net equity after costs, with turnover and costs per
interval, not cumulative. Metrics do not simulate trades, infer costs, or
annualize volatility. Calendar-aware annualization belongs to the engine.
"""

from dataclasses import dataclass
from math import isfinite, log, log1p, sqrt
from numbers import Real
from statistics import fmean, stdev
from typing import ClassVar, Literal

from ...core.contracts import ComponentManifest, EvaluationContext, MetricResult


@dataclass(frozen=True)
class MetricDefinition:
    name: str
    unit: str
    direction: Literal["lower", "higher"]
    minimum_samples: int
    missing_policy: str = "reject"


@dataclass(frozen=True)
class EvaluatorMetadata:
    manifest: ComponentManifest
    metrics: tuple[MetricDefinition, ...]
    parameters: tuple[tuple[str, str | float | tuple[float, ...]], ...] = ()


def _manifest(name: str, description: str) -> ComponentManifest:
    return ComponentManifest(
        id=f"reference/{name}", family="evaluator", version="0.1.0",
        description=description, license="MIT", capabilities=("offline", "settled-evidence"),
    )


def _number(value: float, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a finite real number")
    try:
        result = float(value)
    except (ValueError, OverflowError, TypeError) as error:
        raise ValueError(f"{field} must be a finite real number") from error
    if not isfinite(result):
        raise ValueError(f"{field} must be a finite real number")
    return result


def _result(**metrics: float) -> MetricResult:
    return MetricResult({name: _number(value, name) for name, value in metrics.items()})


def _forecast_pairs(context: EvaluationContext) -> tuple[tuple[float, float], ...]:
    """Match scalar point/probability forecasts exactly to settled labels."""
    if context.equity:
        raise ValueError("Forecast evaluator does not accept portfolio evidence")
    predictions = {}
    for prediction in context.predictions.rows:
        key = (prediction.asset, prediction.origin_at, prediction.target_end)
        if not isinstance(prediction.asset, str) or not prediction.asset.strip():
            raise ValueError("Prediction asset must be nonempty")
        if key in predictions:
            raise ValueError("Duplicate prediction index")
        if prediction.quantiles:
            raise ValueError("Expected scalar prediction; quantiles not supported")
        predictions[key] = _number(prediction.value, "prediction")
    labels = {}
    for label in context.labels:
        key = (label.asset, label.origin_at, label.target_end)
        if not isinstance(label.asset, str) or not label.asset.strip():
            raise ValueError("Label asset must be nonempty")
        if key in labels:
            raise ValueError("Duplicate label index")
        labels[key] = _number(label.value, "label")
    if not predictions or predictions.keys() != labels.keys():
        raise ValueError("Expected nonempty, exactly matched prediction/label cohort")
    return tuple((predictions[key], labels[key]) for key in sorted(predictions))


class ReturnErrors:
    """MAE and RMSE in fractional log-return units, not price or percentage points."""

    manifest: ClassVar[ComponentManifest] = _manifest("return-errors", "Log-return forecast MAE and RMSE")
    metadata: ClassVar[EvaluatorMetadata] = EvaluatorMetadata(manifest, (
        MetricDefinition("mae", "log return", "lower", 1),
        MetricDefinition("rmse", "log return", "lower", 1),
    ))

    def evaluate(self, context: EvaluationContext) -> MetricResult:
        errors = [_number(abs(predicted - actual), "absolute error")
                  for predicted, actual in _forecast_pairs(context)]
        # Normalize before squaring to retain finite results for representable
        # large errors without overflow or relying on platform rounding.
        scale = max(errors)
        rmse = scale * sqrt(fmean((error / scale) ** 2 for error in errors)) if scale else 0.0
        mae = scale * fmean(error / scale for error in errors) if scale else 0.0
        return _result(mae=mae, rmse=rmse)


@dataclass(frozen=True)
class DirectionScores:
    """Binary up-direction accuracy, Brier score and clipped binary log loss.

    Accuracy considers p >= threshold an up prediction. Log loss clips to
    [epsilon, 1-epsilon] before taking logs, so impossible confident outcomes
    incur a large finite penalty. The clipping parameter is explicit metadata.
    Brier and accuracy use the original, unclipped probabilities.
    """

    threshold: float = 0.5
    epsilon: float = 1e-15
    manifest: ClassVar[ComponentManifest] = _manifest("direction-scores", "Binary up-direction metrics")

    def __post_init__(self) -> None:
        if not 0 < _number(self.threshold, "threshold") < 1:
            raise ValueError("threshold must lie strictly between 0 and 1")
        if not 0 < _number(self.epsilon, "epsilon") < 0.5 or 1 - self.epsilon == 1:
            raise ValueError("epsilon must be representable strictly between 0 and 0.5")

    @property
    def metadata(self) -> EvaluatorMetadata:
        return EvaluatorMetadata(self.manifest, (
            MetricDefinition("direction_accuracy", "fraction", "higher", 1),
            MetricDefinition("brier", "squared probability error", "lower", 1),
            MetricDefinition("log_loss", "nats", "lower", 1),
        ), (("threshold", self.threshold), ("epsilon", self.epsilon)))

    def evaluate(self, context: EvaluationContext) -> MetricResult:
        pairs = _forecast_pairs(context)
        if any(not 0 <= probability <= 1 or label not in (0.0, 1.0)
               for probability, label in pairs):
            raise ValueError("Direction scores require probabilities in [0,1] and binary labels")
        accuracy = fmean(float((p >= self.threshold) == bool(y)) for p, y in pairs)
        brier = fmean((p - y) ** 2 for p, y in pairs)
        penalties = []
        for probability, label in pairs:
            # Clip the predicted probability before either log. log1p retains
            # precision for probabilities near zero. Natural log gives nats.
            clipped = min(max(probability, self.epsilon), 1 - self.epsilon)
            penalties.append(-log(clipped) if label else -log1p(-clipped))
        return _result(direction_accuracy=accuracy, brier=brier, log_loss=fmean(penalties))


@dataclass(frozen=True)
class PortfolioScores:
    """Summarize an already simulated, net-of-cost equity ledger.

    'period' is the declared observation cadence (e.g. exchange session,
    UTC day). The input is expected to contain every period; later engine
    validation checks actual calendar completeness. Volatility is sample
    standard deviation of one-period simple returns, not annualized.
    Turnover is sum of per-period traded-notional fractions; costs are
    monetary amounts already reflected in equity. The initial row must be
    a pre-trading baseline, with zero turnover and zero costs.
    """

    period: str
    currency: str
    manifest: ClassVar[ComponentManifest] = _manifest("portfolio-scores", "Simulated net-equity metrics")

    def __post_init__(self) -> None:
        for name in ("period", "currency"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be explicit and nonempty")

    @property
    def metadata(self) -> EvaluatorMetadata:
        return EvaluatorMetadata(self.manifest, (
            MetricDefinition("total_return", "fraction", "higher", 2),
            MetricDefinition("volatility", f"fraction per {self.period}", "lower", 3),
            MetricDefinition("max_drawdown", "positive fraction", "lower", 2),
            MetricDefinition("turnover", "sum of traded-notional fractions", "lower", 2),
            MetricDefinition("costs", self.currency, "lower", 2),
        ), (("period", self.period), ("currency", self.currency)))

    def evaluate(self, context: EvaluationContext) -> MetricResult:
        if context.predictions.rows or context.labels:
            raise ValueError("Portfolio evaluator does not accept prediction/label evidence")
        points = context.equity
        if len(points) < 3:
            raise ValueError("Portfolio metrics require baseline plus at least two periods")
        if any(left.at >= right.at for left, right in zip(points, points[1:])):
            raise ValueError("Equity timestamps must be strictly increasing")
        values = [_number(point.equity, "equity") for point in points]
        turn = [_number(point.turnover, "turnover") for point in points]
        costs = [_number(point.costs, "costs") for point in points]
        if min(values) <= 0 or min(turn) < 0 or min(costs) < 0:
            raise ValueError("Equity must be positive; turnover and costs nonnegative")
        if turn[0] != 0 or costs[0] != 0:
            raise ValueError("Initial baseline must have zero turnover and costs")
        returns = [_number(right / left - 1, "period return")
                   for left, right in zip(values, values[1:])]
        peak = values[0]
        drawdown = 0.0
        for value in values:
            peak = max(peak, value)
            drawdown = max(drawdown, 1 - value / peak)
        return _result(
            total_return=values[-1] / values[0] - 1,
            volatility=stdev(returns), max_drawdown=drawdown,
            turnover=sum(turn), costs=sum(costs),
        )
