from dataclasses import dataclass, replace

RISK_CUTOFF = 25
BORROW_REASON = 'CROSS_ZONE_BORROW'


@dataclass(frozen=True, slots=True)
class Policy:
    capacity: int
    group_quota: int
    trigger: float

    @classmethod
    def select(cls, capacity, mode):
        if type(capacity) is not int or not 1 <= capacity <= 60:
            raise ValueError('本班额度须在 1 至 60 之间')
        if mode == 'balanced':
            per_group = max(3, (capacity*3 + 4)//5)
            return cls(capacity, per_group, RISK_CUTOFF)
        if mode == 'focus':
            return cls(capacity, capacity, RISK_CUTOFF * .92)
        raise ValueError('未知复核策略')


@dataclass(frozen=True, slots=True)
class RuleNotice:
    rule_id: str
    meaning: str
    hard: bool = False


@dataclass(frozen=True, slots=True)
class Job:
    key: str
    cohort: str
    estimate: float
    lower: float | None
    upper: float | None
    cost: int
    state: str
    reason: str
    summary: str
    priority: float
    rule_hits: tuple[str, ...]
    borrowed_from: str | None = None
    borrowed_units: int = 0

    def change(self, state, reason, summary):
        return replace(self, state=state, reason=reason, summary=summary)

    def borrow(self, lender, units, reason, summary):
        if self.state != '候补':
            raise ValueError('只有候补单可以跨区借位')
        if lender == self.cohort:
            raise ValueError('借位单须跨区签发')
        if units != self.cost:
            raise ValueError('借位工位须与单据用量一致')
        return replace(self, state='已分派', reason=reason, summary=summary,
                       borrowed_from=lender, borrowed_units=units)


@dataclass(frozen=True, slots=True)
class BorrowOrder:
    key: str
    borrower: str
    lender: str
    units: int

    def __post_init__(self):
        if self.borrower == self.lender:
            raise ValueError('借位单须跨区签发')
        if self.units <= 0:
            raise ValueError('借位工位数须为正整数')


@dataclass(frozen=True, slots=True)
class Plan:
    jobs: tuple[Job, ...]
    capacity: int
    balance: int
    used_by_group: tuple[tuple[str, int], ...]
    borrowings: tuple[BorrowOrder, ...] = ()
    lent_by_group: tuple[tuple[str, int], ...] = ()
    borrowed_by_group: tuple[tuple[str, int], ...] = ()
    reserved_by_group: tuple[tuple[str, int], ...] = ()
