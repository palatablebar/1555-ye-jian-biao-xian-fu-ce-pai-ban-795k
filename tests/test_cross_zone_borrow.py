from copy import deepcopy
from linebeads.pipeline import execute

ZONES = ('甲区', '乙区', '丙区')


def record(key, cohort, day, received, result_day, outcome, *, traffic=40):
    return dict(key=key, cohort=cohort, day=day, received=received, revision=1,
                result_day=result_day, outcome=outcome, observed=True,
                retro_cd=200, age_days=100, wet_pct=20, traffic_k=traffic,
                beads_g=300, surface_c=20)


def borrowing_batch():
    """Mature history in three zones plus a live batch where one zone overruns its quota."""
    records = [record(f'T{i}', ZONES[i % 3], 2 + i, 3 + i, 5 + i, 30 + (i % 4),
                      traffic=40 if i % 2 else 20) for i in range(30)]
    records += [record(f'C{i}', ZONES[i % 3], 44 + i, 45 + i, 47 + i, 30 + (i % 4),
                       traffic=40 if i % 2 else 20) for i in range(12)]
    records += [record(f'R{i}', ZONES[i % 3], 66 + i, 67 + i, 69 + i, 30 + (i % 4),
                       traffic=40 if i % 2 else 20) for i in range(12)]
    # Six cost-2 甲区 candidates; 乙区 fills a little of its quota so surplus remains.
    records += [record(f'L{i}', '甲区', 88, 90, None, None) for i in range(6)]
    records += [record(f'M{i}', '乙区', 88, 90, None, None, traffic=20) for i in range(2)]
    return records


def stage_records(result, item):
    return [row for row in result['sections'][6]['records'] if row.get('核对项') == item]


def test_cross_zone_borrow_signed_and_reconciled():
    result = execute(borrowing_batch(), 12, 'balanced', as_of=96)
    borrows = stage_records(result, '借位单')
    assert len(borrows) == 1
    borrow = borrows[0]
    assert (borrow['借出区'], borrow['借入区'], borrow['工位']) == ('乙区', '甲区', 2)
    borrowed = next(row for row in result['rows'] if row['key'] == borrow['单号'])
    assert borrowed['state'] == '已分派' and borrowed['reason'] == 'CROSS_ZONE_BORROW'
    assert borrowed['borrowed_from'] == '乙区' and borrowed['borrowed_units'] == 2
    ledgers = {row['核对项']: row['工位'] for row in result['sections'][6]['records'] if '工位' in row}
    assert ledgers['借出合计'] == ledgers['借入合计'] == ledgers['实际补派'] == 2


def test_borrow_order_is_reproducible():
    forward = execute(borrowing_batch(), 12, 'balanced', as_of=96)
    backward = execute(list(reversed(borrowing_batch())), 12, 'balanced', as_of=96)
    assert forward['run_id'] == backward['run_id']
    assert forward['rows'] == backward['rows']
    assert stage_records(forward, '借位单') == stage_records(backward, '借位单')


def test_borrow_requires_calibrated_zone():
    # Recohort the live 甲区 tickets to an unseen zone: no interval, so no borrowing.
    records = borrowing_batch()
    for row in records:
        if row['key'].startswith('L'):
            row['cohort'] = '临时接管区'
    result = execute(records, 12, 'balanced', as_of=96)
    assert stage_records(result, '借位单') == []
    assert all(row['borrowed_from'] is None for row in result['rows'])
