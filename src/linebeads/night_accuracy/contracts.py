from dataclasses import dataclass
from ..bead_kernel.contracts import Prediction

RISK_MODE = False


@dataclass(frozen=True, slots=True)
class Verification:
    method: str
    parameters: tuple
    size: int
    positives: int | None
    zones: tuple[tuple[str, tuple[float, float]], ...] = ()

    def __post_init__(self):
        if self.size < 0 or self.positives is not None and not 0 <= self.positives <= self.size:
            raise ValueError('校准回查计数失衡')
        if len({zone for zone, _ in self.zones}) != len(self.zones):
            raise ValueError('分区校准区间重复')

    def zone_parameters(self, cohort):
        """Return the zone's own decay interval, or None when it was never calibrated."""
        for zone, parameters in self.zones:
            if zone == cohort:
                return parameters
        return None


@dataclass(frozen=True, slots=True)
class Assessment:
    raw: Prediction
    estimate: float
    lower: float | None
    upper: float | None
    uncertain: bool
    zone_calibrated: bool = True


@dataclass(frozen=True, slots=True)
class CalibrationRow:
    index: int
    predicted: float | None
    observed: float | None
    count: int


@dataclass(frozen=True, slots=True)
class ModelReport:
    status: str
    count: int
    mae: float | None
    error: float | None
    buckets: tuple[CalibrationRow, ...]
    auxiliary: int | float | None
