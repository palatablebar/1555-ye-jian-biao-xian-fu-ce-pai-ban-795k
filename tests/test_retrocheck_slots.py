from dataclasses import replace
import pytest
from linebeads.retrocheck_slots.contracts import RISK_CUTOFF, Policy, BORROW_REASON
from linebeads.retrocheck_slots.service import (confidence_weight, plan_jobs, recommend,
                                                borrow_evidence, reaches_lower_line)
from linebeads.night_accuracy.contracts import Assessment


def test_hard_rule_precedes_outside_reference(prediction):
    # TRAP-19
    raw = replace(prediction, input_values=(113, 231, 84, 38, 229, 29))
    graded = Assessment(raw,RISK_CUTOFF*2,None,None,True)
    decision = recommend(graded,{raw.key},Policy.select(12,'balanced'))
    assert decision.state == '暂停' and decision.reason == 'WET_LOW_LIGHT'
    assert decision.rule_hits[0] == 'WET_LOW_LIGHT'


def test_capacity_never_increases_on_dispatch(prediction):
    records = [Assessment(replace(prediction,key=str(i),input_values=(295.0, 227.0, 46.0, 38.0, 300.0, 19.5)),RISK_CUTOFF*2,None,None,False) for i in range(8)]
    resolved = plan_jobs(records,(),5,'focus')
    used = sum(item.cost for item in resolved.jobs if item.state == '已分派')
    assert resolved.balance + used == resolved.capacity == 5
    assert used > 0


def test_frontier_rejection_requires_manual_review(prediction):
    assessments = [Assessment(prediction,RISK_CUTOFF*2,None,None,True)]
    report = plan_jobs(assessments,[prediction.key],8)
    assert report.jobs[0].state in {'人工判读','暂停'}
    assert report.balance == 8


def test_round_robin_group_budget_prevents_starvation(prediction):
    records = [Assessment(replace(prediction,key=f't{i}',input_values=(295.0, 227.0, 46.0, 38.0, 300.0, 19.5)),RISK_CUTOFF*2,None,None,False) for i in range(10)]
    plan = plan_jobs(records,(),12)
    assert len(plan.used_by_group) == 1
    assert all(used <= Policy.select(12,'balanced').group_quota for _,used in plan.used_by_group)


def test_critical_weight_is_stable_for_large_estimates():
    assert confidence_weight(1e200,1) == 1
    assert confidence_weight(-1e200,1) == 0
    assert confidence_weight(1,1) == .5


def test_policy_rejects_invalid_strategy():
    with pytest.raises(ValueError,match='策略'):
        Policy.select(10,'unlisted')
    with pytest.raises(ValueError,match='额度'):
        Policy.select(True,'focus')


def test_duplicate_stage_work_rejected(prediction):
    request = Assessment(prediction,RISK_CUTOFF*2,None,None,False)
    with pytest.raises(ValueError,match='重复'):
        plan_jobs([request,request],(),12)


def ticket(source, key, cohort, lower, upper, *, cost=2, calibrated=True):
    """Synthetic assessment with an explicit per-zone decay interval."""
    traffic = 40 if cost == 2 else 20
    raw = replace(source, key=key, cohort=cohort, input_values=(200, 100, 20, traffic, 300, 20))
    return Assessment(raw, (lower + upper) / 2, lower, upper, False, calibrated)


def test_cross_zone_borrow_dispatches_lower_line_waitlist(prediction):
    # 甲区 quota 8 (capacity 12): four cost-2 tickets fill it, the fifth borrows from 乙区.
    records = [ticket(prediction, f'A{i}', '甲区', 30, 40) for i in range(5)]
    records.append(ticket(prediction, 'B0', '乙区', 10, 15))  # observed, never a candidate
    plan = plan_jobs(records, (), 12, 'balanced')
    borrowed = [job for job in plan.jobs if job.borrowed_from]
    assert [job.key for job in borrowed] == ['A4']
    borrowed_job = borrowed[0]
    assert borrowed_job.state == '已分派' and borrowed_job.reason == BORROW_REASON
    assert (borrowed_job.borrowed_from, borrowed_job.borrowed_units) == ('乙区', 2)
    assert plan.borrowings[0].lender == '乙区' and plan.borrowings[0].borrower == '甲区'
    # Lending slot is charged to the lender, so the zone ledger stays balanced.
    assert dict(plan.used_by_group) == {'甲区': 8, '乙区': 2}


def test_borrow_evidence_reconciles_lent_borrowed_and_supplemental(prediction):
    records = [ticket(prediction, f'A{i}', '甲区', 30, 40) for i in range(5)]
    records.append(ticket(prediction, 'B0', '乙区', 10, 15))
    plan = plan_jobs(records, (), 12, 'balanced')
    rows = {row['核对项']: row for row in borrow_evidence(plan)}
    assert rows['借出合计']['工位'] == rows['借入合计']['工位'] == rows['实际补派']['工位'] == 2
    lending = sum(units for _, units in plan.lent_by_group)
    borrowing = sum(units for _, units in plan.borrowed_by_group)
    assert lending == borrowing == 2


def test_lower_bound_must_reach_line_to_borrow(prediction):
    records = [ticket(prediction, f'A{i}', '甲区', 30, 40) for i in range(4)]
    records.append(ticket(prediction, 'A4', '甲区', 10, 40))  # lower bound below the line cannot borrow
    records.append(ticket(prediction, 'B0', '乙区', 10, 15))
    plan = plan_jobs(records, (), 12, 'balanced')
    capped = next(job for job in plan.jobs if job.key == 'A4')
    assert capped.state == '候补' and capped.reason == 'GROUP_CAP_REACHED'
    assert not plan.borrowings and not reaches_lower_line(capped, Policy.select(12,'balanced').trigger)


def test_missing_zone_interval_stops_borrowing(prediction):
    records = [ticket(prediction, f'A{i}', '甲区', 30, 40) for i in range(5)]
    records.append(ticket(prediction, 'B0', '乙区', 10, 15, calibrated=False))
    plan = plan_jobs(records, (), 12, 'balanced')
    assert not plan.borrowings
    waitlisted = next(job for job in plan.jobs if job.key == 'A4')
    assert waitlisted.state == '候补'


def test_lender_reserves_free_quota_for_its_own_upper_line_tickets(prediction):
    # 乙区 free quota must stay for its own upper-line ticket held back by the route
    # instrument timing; only the surplus beyond that reserve may be lent elsewhere.
    from linebeads.retrocheck_slots.service import _quota_state
    from linebeads.retrocheck_slots.constraints import WorkOrder
    policy = Policy.select(12, 'balanced')  # group quota 8
    upper = ticket(prediction, 'B1', '乙区', 30, 40, cost=1)
    lower = ticket(prediction, 'B2', '乙区', 10, 15, cost=1)
    upper_order = WorkOrder(recommend(upper, (), policy), upper)
    lower_order = WorkOrder(recommend(lower, (), policy), lower)
    work = [upper_order, lower_order]
    allocated = {
        upper_order.job.key: upper_order.job.change('候补', 'RETROREFLECTOMETER_QUOTA', '配时已满'),
        lower_order.job.key: lower_order.job.change('候补', 'RETROREFLECTOMETER_QUOTA', '配时已满'),
    }
    free, reserved = _quota_state(work, allocated, policy)
    assert free['乙区'] == 8
    assert reserved['乙区'] == 1  # only the upper-line ticket's one unit is kept


def test_lender_without_local_upper_line_pressure_lends_surplus(prediction):
    records = [ticket(prediction, f'A{i}', '甲区', 30, 40) for i in range(5)]
    records.append(ticket(prediction, 'B0', '乙区', 10, 15))
    plan = plan_jobs(records, (), 12, 'balanced')
    assert plan.borrowings and plan.reserved_by_group == ()
    assert all(job.state == '已分派' for job in plan.jobs if job.key == 'A4')


def test_borrowing_prefers_serving_more_lower_line_tickets(prediction):
    # Two zones' cost-1 tickets compete for a two-unit lendable surplus; both are
    # served, smallest first, so the most lower-line waitlisted tickets go out.
    from linebeads.retrocheck_slots.service import allocate
    records = [ticket(prediction, f'A{i}', '甲区', 30, 40) for i in range(2)]
    records.append(ticket(prediction, 'A2', '甲区', 30, 40, cost=1))  # quota 4: group-capped
    records += [ticket(prediction, f'C{i}', '丙区', 30, 40) for i in range(2)]
    records.append(ticket(prediction, 'C2', '丙区', 30, 40, cost=1))  # group-capped
    records.append(ticket(prediction, 'B0', '乙区', 30, 40))           # lender: 2 used, 2 free
    plan = allocate(records, frozenset(), Policy(20, 4, 25))
    borrowed = [order.key for order in plan.borrowings]
    assert borrowed == ['A2', 'C2']
    assert all(order.lender == '乙区' for order in plan.borrowings)
    assert sum(units for _, units in plan.lent_by_group) == 2


def test_borrowing_is_stable_under_input_order(prediction):
    records = [ticket(prediction, f'A{i}', '甲区', 30, 40) for i in range(5)]
    records += [ticket(prediction, f'B{i}', '乙区', 10, 15) for i in range(2)]
    records += [ticket(prediction, f'C{i}', '丙区', 26, 30, cost=1) for i in range(3)]
    forward = plan_jobs(records, (), 12, 'balanced')
    backward = plan_jobs(list(reversed(records)), (), 12, 'balanced')
    assert [(j.key, j.state, j.reason, j.borrowed_from) for j in forward.jobs] == \
           [(j.key, j.state, j.reason, j.borrowed_from) for j in backward.jobs]
    assert forward.borrowings == backward.borrowings
    assert forward.used_by_group == backward.used_by_group
