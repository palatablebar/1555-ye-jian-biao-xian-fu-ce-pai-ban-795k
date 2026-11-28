from .operating_ledger import operating_ledger
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import exp, isfinite

from .contracts import RuleNotice, Job, Plan, Policy, BorrowOrder, RISK_CUTOFF, BORROW_REASON
from .constraints import (WorkOrder, apply_retrocheck_slots, instrument_units,
                          wet_surface_pause, ROUTE_INSTRUMENT_CAP)


def measures(raw):
    return tuple(raw)


def signals(data, estimate, missing=()):
    absent=frozenset(missing)
    retro_cd, age_days, wet_pct, traffic_k, beads_g, surface_c = data
    hits = []
    if not absent.intersection(('retro_cd', 'wet_pct')) and (wet_pct >= 75 and retro_cd <= 140):
        hits.append(RuleNotice('WET_LOW_LIGHT', '潮湿低反光，现场复测', hard=True))
    if not absent.intersection(('age_days', 'traffic_k')) and (age_days >= 300 and traffic_k >= 40):
        hits.append(RuleNotice('LONG_SERVICE', '高暴露路段优先复测', hard=False))
    if not absent.intersection(('retro_cd', 'beads_g')) and (beads_g < 210 and retro_cd < 230):
        hits.append(RuleNotice('BEAD_SUPPLY', '核对投放班组记录', hard=False))
    return tuple(hits)


def expected_load(measurements):
    retro_cd, age_days, wet_pct, traffic_k, beads_g, surface_c = measurements
    return 1 + int(traffic_k >= 38)


def dispatch_pressure(values, estimate):
    retro_cd, age_days, wet_pct, traffic_k, beads_g, surface_c = values
    return max(0,180-retro_cd)/55 + wet_pct/80 + traffic_k/110


def confidence_weight(estimate, cutoff):
    shifted = (estimate - cutoff) / max(.5, abs(cutoff) * .35)
    if shifted >= 0:
        return 1 / (1 + exp(-shifted))
    bounded = exp(shifted)
    return bounded / (1 + bounded)


def recommend(assessment, attention, policy):
    raw = assessment.raw
    data = measures(raw.input_values)
    estimate = assessment.estimate
    domain_codes = signals(data, estimate, raw.missing)
    level = confidence_weight(estimate, policy.trigger)
    cost = expected_load(data)
    if not isfinite(estimate) or not 1 <= cost <= 12:
        raise ValueError('处置量不在有效范围')
    if domain_codes and domain_codes[0].hard:
        state = '暂停'
        reason = domain_codes[0].rule_id
        summary = domain_codes[0].meaning
    elif raw.key in attention or assessment.uncertain:
        state = '人工判读'
        reason = 'OUT_OF_REFERENCE' if raw.key in attention else 'INSUFFICIENT_CALIBRATION'
        summary = '分布偏移或校准量不足，需核对原始单据'
    elif domain_codes or estimate >= policy.trigger:
        state = '候选'
        reason = domain_codes[0].rule_id if domain_codes else 'ABOVE_TRIGGER'
        summary = domain_codes[0].meaning if domain_codes else '达到本班复核阈值'
    else:
        state = '观察'
        reason = 'BELOW_TRIGGER'
        summary = '保留记录并等待下一次巡查'
    return Job(raw.key, raw.cohort, round(estimate, 4), assessment.lower, assessment.upper, cost,
               state, reason, summary, round(level, 5), tuple(item.rule_id for item in domain_codes))


def reaches_lower_line(job, trigger):
    """A waitlisted ticket may borrow only when its own lower bound reaches the line."""
    return job.lower is not None and job.lower >= trigger


def reaches_upper_line(job, trigger):
    """The line a lender must still be able to cover from its own quota after lending."""
    return job.upper is not None and job.upper >= trigger


def local_quota_wait(job):
    """Tickets whose own zone quota blocked them and so may be re-signed as borrowers."""
    return job.state == '候补' and job.reason == 'GROUP_CAP_REACHED'


def upper_line_wait(job, trigger):
    """A zone's own waitlisted ticket whose upper bound still reaches the line.

    These are the local tickets a lender could still be expected to send out, so
    it must keep enough of its quota for them before lending any of it away.
    """
    return job.state == '候补' and reaches_upper_line(job, trigger)


@dataclass(slots=True)
class _BorrowState:
    policy: Policy
    remaining: int
    used: dict = field(default_factory=lambda: defaultdict(int))
    probe_tally: Counter = field(default_factory=Counter)
    orders: list = field(default_factory=list)
    lent: dict = field(default_factory=lambda: defaultdict(int))


def _quota_state(work, allocated, policy):
    """Free zone quota and the slots each zone must keep for its own upper-line tickets.

    ``free`` charges borrowed tickets to their lending zone (the zone that
    actually paid the slot). ``reserved`` keeps, within the zone's own free
    quota, enough for the upper-line tickets that could still go out: the
    cheapest such tickets are packed first so the reserve covers every local
    upper-line ticket that a free slot could actually send out. A ticket too big
    for the remaining free quota cannot go out and reserves nothing. The shared
    nightly capacity is not part of this reserve.
    """
    charged = defaultdict(int)
    for job in allocated.values():
        if job.state == '已分派':
            charged[job.borrowed_from or job.cohort] += job.cost
    zones = {order.job.cohort for order in work}
    free = {zone: max(0, policy.group_quota - charged.get(zone, 0)) for zone in zones}
    pending = defaultdict(list)
    for order in work:
        job = allocated.get(order.job.key, order.job)
        if upper_line_wait(job, policy.trigger):
            pending[job.cohort].append(job.cost)
    reserved = {}
    for zone, costs in pending.items():
        left = free[zone]
        held = 0
        for cost in sorted(costs):
            if cost <= left:
                left -= cost
                held += cost
        if held:
            reserved[zone] = held
    return free, reserved


def _zone_calibration(assessments):
    """Per-zone flag: the zone has its own calibrated decay interval.

    If any ticket of a zone was scored without a zone-specific interval, that
    zone has no interval and is barred from both borrowing and lending.
    """
    calibrated = {}
    for assessment in assessments:
        zone = assessment.raw.cohort
        flag = bool(getattr(assessment, 'zone_calibrated', True))
        calibrated[zone] = calibrated.get(zone, True) and flag
    return calibrated


def _borrow_surplus(state, work, allocated, candidates, assessments):
    """Sign cross-zone borrowing for waitlisted tickets whose own zone quota is full.

    A ticket may borrow only when its own zone and the lending zone both carry a
    zone-calibrated decay interval; a missing interval stops borrowing. The
    ticket's lower bound must reach the line. A lender keeps the quota its own
    upper-line tickets still need, so lending never squeezes the lender's local
    upper-line dispatch. Each ticket borrows its whole cost from one single zone.
    When several zones compete for the surplus, cheaper tickets are served first
    so that the most lower-line waitlisted tickets can go out.
    """
    policy = state.policy
    calibrated = _zone_calibration(assessments)
    by_key = {order.job.key: order for order in candidates}
    queue = [by_key[key] for key, job in allocated.items()
             if local_quota_wait(job) and reaches_lower_line(job, policy.trigger)]
    queue.sort(key=lambda order: (order.job.cost, not bool(order.job.rule_hits),
                                  -dispatch_pressure(order.assessment.raw.input_values, order.job.estimate),
                                  -order.job.priority, order.job.key))
    for order in queue:
        job = allocated[order.job.key]
        cost = job.cost
        if not calibrated.get(job.cohort, False):
            continue
        if state.remaining < cost or wet_surface_pause(order):
            continue
        need = instrument_units(order)
        if state.probe_tally[job.cohort] + need > ROUTE_INSTRUMENT_CAP:
            continue
        free, reserved = _quota_state(work, allocated, policy)
        lendable = {zone: free[zone] - reserved.get(zone, 0)
                    for zone, flag in calibrated.items()
                    if zone != job.cohort and flag and zone in free}
        affordable = sorted((units, zone) for zone, units in lendable.items() if units >= cost)
        if not affordable:
            continue
        _, lender = affordable[0]
        state.remaining -= cost
        state.used[lender] += cost
        state.lent[lender] += cost
        state.probe_tally[job.cohort] += need
        allocated[job.key] = job.borrow(lender, cost, BORROW_REASON,
                                        f'本区额度已满，向 {lender} 借 {cost} 个工位')
        state.orders.append(BorrowOrder(job.key, job.cohort, lender, cost))


def allocate(assessments, attention, policy):
    work = [WorkOrder(recommend(assessment, attention, policy), assessment) for assessment in assessments]
    if len({item.job.key for item in work}) != len(work):
        raise ValueError('待处理单据编号重复')
    candidates = sorted((order for order in work if order.job.state == '候选'),
                        key=lambda order: (not bool(order.job.rule_hits), -dispatch_pressure(order.assessment.raw.input_values, order.job.estimate),
                                           -order.job.priority, order.job.cost, order.job.key))
    state = _BorrowState(policy, policy.capacity)
    allocated = {}

    def wait(order, reason, evidence):
        allocated[order.job.key] = order.job.change('候补', reason, evidence)

    def admit(order):
        job = order.job
        if job.cost > state.remaining:
            wait(order,'CAPACITY_REACHED','剩余作业额度不足')
        elif state.used[job.cohort] + job.cost > policy.group_quota:
            wait(order,'GROUP_CAP_REACHED','已达分区额度上限')
        else:
            state.remaining -= job.cost
            state.used[job.cohort] += job.cost
            allocated[job.key] = job.change('已分派', job.reason, job.summary)
            return True
        return False

    state.probe_tally = apply_retrocheck_slots(candidates, admit, wait)
    if set(allocated) != {item.job.key for item in candidates}:
        raise ArithmeticError('存在未经过工位规则的候选单据')
    _borrow_surplus(state, work, allocated, candidates, assessments)
    _, reserved = _quota_state(work, allocated, policy)
    if sum(state.used.values()) + state.remaining != policy.capacity:
        raise ArithmeticError('派发余额核对失败')
    resolved = sorted((allocated.get(item.job.key,item.job) for item in work),
                      key=lambda job: (job.state != '已分派', job.state == '观察', -job.priority, job.key))
    borrowed_by_group = tuple(sorted(
        (zone, sum(order.units for order in state.orders if order.borrower == zone))
        for zone in {order.borrower for order in state.orders}
    ))
    return Plan(tuple(resolved), policy.capacity, state.remaining, tuple(sorted(state.used.items())),
                borrowings=tuple(sorted(state.orders, key=lambda order: order.key)),
                lent_by_group=tuple(sorted((zone, units) for zone, units in state.lent.items() if units)),
                borrowed_by_group=borrowed_by_group,
                reserved_by_group=tuple(sorted((zone, units) for zone, units in reserved.items() if units)))


def plan_jobs(assessments, attention, capacity, mode='balanced'):
    return allocate(assessments, frozenset(attention), Policy.select(capacity, mode))


def action_evidence(plan):
    counts = Counter(job.state for job in plan.jobs)
    status = [{'处置': state, '单量': count} for state, count in sorted(counts.items())]
    status.extend({'处置': '分区 ' + group, '额度': cost} for group, cost in plan.used_by_group)
    if plan.borrowings:
        status.append({'处置': BORROW_REASON, '单量': len(plan.borrowings)})
    status += [{'处置': '剩余额度', '额度': plan.balance}]
    return status


def borrow_evidence(plan):
    """Reconcile lending, borrowing and the actual supplemental dispatch."""
    if not plan.borrowings:
        return []
    rows = [{'核对项': '借位单', '单号': order.key, '借出区': order.lender, '借入区': order.borrower,
             '工位': order.units} for order in plan.borrowings]
    rows.extend({'核对项': '借出区合计', '单号': '—', '借出区': zone, '借入区': '—', '工位': units}
                for zone, units in plan.lent_by_group)
    rows.extend({'核对项': '借入区合计', '单号': '—', '借出区': '—', '借入区': zone, '工位': units}
                for zone, units in plan.borrowed_by_group)
    rows.extend({'核对项': '本区预留', '单号': '—', '借出区': zone, '借入区': '—', '工位': units}
                for zone, units in plan.reserved_by_group)
    lent_total = sum(units for _, units in plan.lent_by_group)
    borrowed_total = sum(units for _, units in plan.borrowed_by_group)
    supplemental = sum(job.borrowed_units for job in plan.jobs if job.state == '已分派')
    rows.append({'核对项': '借出合计', '单号': '—', '借出区': '—', '借入区': '—', '工位': lent_total})
    rows.append({'核对项': '借入合计', '单号': '—', '借出区': '—', '借入区': '—', '工位': borrowed_total})
    rows.append({'核对项': '实际补派', '单号': '—', '借出区': '—', '借入区': '—', '工位': supplemental})
    if not lent_total == borrowed_total == supplemental:
        raise ArithmeticError('借出、借入与实际补派不相符')
    return rows


def segment_focus(raw):
    wet_pct = raw[2]
    return int(wet_pct//18)


def operating_group(assessments, progression):
    source={line.raw.key:line.raw.input_values for line in assessments}
    cells=Counter()
    for work in progression.jobs:
        if work.state != '已分派':
            continue
        band=segment_focus(source[work.key])
        cells[work.cohort,band] += work.cost
    return [{ '作业区': zone, '巡线班位': band, '班组用量': total } for (zone,band),total in sorted(cells.items())]
