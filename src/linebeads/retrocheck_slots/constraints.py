from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

from .contracts import Job

ROUTE_INSTRUMENT_CAP = 5


@dataclass(frozen=True, slots=True)
class WorkOrder:
    job: Job
    assessment: Any

    def __post_init__(self):
        if self.job.key != self.assessment.raw.key:
            raise ValueError('处置工位与单据不匹配')


def instrument_units(segment):
    """Return the retroreflectometer timing units demanded by one ticket.

    The per-route instrument quota is unchanged by cross-zone borrowing, so the
    same demand calculation is reused by both the local and the lending pass.
    """
    light, age, humidity, cars, beads, surface = segment.assessment.raw.input_values
    return 2 if humidity>=55 or cars>=52 else 1


def wet_surface_pause(segment):
    light, age, humidity, cars, beads, surface = segment.assessment.raw.input_values
    return surface<=5 and humidity>58


def apply_retrocheck_slots(roads, admit: Callable, wait: Callable):
    probe_tally = Counter()
    for segment in roads:
        route = segment.job.cohort
        required = instrument_units(segment)
        if wet_surface_pause(segment):
            wait(segment, 'WET_SURFACE_PRECISION', '先记录湿面夜温，等可测窗口')
            continue
        if probe_tally[route]+required > ROUTE_INSTRUMENT_CAP:
            wait(segment, 'RETROREFLECTOMETER_QUOTA', '该路线的夜间复测配时已满')
        elif admit(segment):
            probe_tally[route] += required
    return probe_tally
