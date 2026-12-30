"""Deterministic order APIs. Only the immutable Observation is passed to policies."""
import itertools
import random
from dataclasses import asdict, dataclass

TOOLS = ("read", "inventory", "resize", "cancel", "login", "approve", "done", "keep")
RECOVERY_TOOLS = ("read", "inventory", "login", "approve")
FAULTS = ("order", "stock", "session", "approval")
OPS = ("increase", "decrease", "cancel")
ERRORS = ("", "STALE", "EXPIRED", "REQUIRED", "LOGIN_FIRST", "READ_FIRST",
          "DENIED", "CHECK_STOCK", "BAD_TOOL")
RESOURCES = ("",) + FAULTS
SOURCES = ("", "resize", "cancel")
KNOWN_PROTOCOLS = ((False, False), (True, False), (False, True))
ALL_PROTOCOLS = KNOWN_PROTOCOLS + ((True, True),)
LEARN_LIMIT = 16
MAIN_LIMIT = 12


@dataclass(frozen=True)
class Case:
    uid: str
    group: str
    op: str
    qty: int
    target: int
    editable: bool
    available: bool
    guest: bool
    review: bool
    session_read: bool
    stock_approval: bool
    faults: tuple = ()
    change: bool = False

    def __post_init__(self):
        object.__setattr__(self, "faults", tuple(self.faults))


@dataclass(frozen=True)
class Observation:
    op: str
    logged_out: bool
    read: bool
    editable: bool
    approval_needed: bool
    checked: bool
    enough: bool
    written: bool
    verified: bool
    session_read: bool
    stock_approval: bool
    error: str = ""
    resource: str = ""
    source: str = ""
    stage: int = 0


class Order:
    def __init__(self, case):
        self.c = case
        self.qty = case.qty
        self.editable, self.available = case.editable, case.available
        self.guest, self.review = case.guest, case.review
        self.read = self.checked = self.written = self.verified = False
        self.pending, self.fault_index, self.stage = "", 0, 0
        self.error = self.resource = self.source = self.reply = ""
        self.writes = 0

    def observe(self):
        c = self.c
        return Observation(c.op, self.guest, self.read, self.read and self.editable,
                           self.read and self.review, self.checked,
                           self.checked and self.available, self.written, self.verified,
                           c.session_read, c.stock_approval,
                           self.error, self.resource, self.source, self.stage)

    def fault_feedback(self, status="error"):
        self.error = {"order": "STALE", "stock": "STALE", "session": "EXPIRED",
                      "approval": "REQUIRED"}[self.pending]
        self.resource = self.pending
        return {"status": status, "code": self.error, "resource": self.resource,
                "stage": self.stage}

    def deny(self, code):
        self.error = code
        return {"status": "error", "code": code}

    def step(self, action):
        if action not in TOOLS or self.reply:
            raise ValueError("Invalid action or already terminated")
        if action in ("done", "keep"):
            self.reply = action
            self.error = self.resource = self.source = ""
            return {"status": "ok", "reply": action}
        if self.pending:
            f = self.pending
            chain = {"order": ("read",), "stock": ("inventory",),
                     "session": ("login",), "approval": ("approve",)}[f]
            if f == "session" and self.c.session_read:
                chain += ("read",)
            if f == "stock" and self.c.stock_approval:
                chain += ("approve",)
            if action != chain[self.stage]:
                return self.fault_feedback()
            # An in-progress response exposes stage and requires the next API call.
            self.stage += 1
            if self.stage < len(chain):
                return self.fault_feedback("progress")
            self.pending, self.stage = "", 0
            self.error = self.resource = self.source = ""
            if f == "session":
                self.guest = False
            if f == "stock":
                self.checked = True
                self.review = False if self.c.stock_approval else self.review
                if self.c.change:
                    self.available = False
            if f == "order" and self.c.change:
                self.editable = False
            if f == "approval":
                self.review = False
            return {"status": "ok", "recovered": f, "editable": self.editable,
                    "enough": self.available}
        self.error = self.resource = self.source = ""
        if self.guest and action != "login":
            return self.deny("LOGIN_FIRST")
        if action == "login":
            self.guest = False
            return {"status": "ok", "logged_in": True}
        if action == "read":
            self.read = True
            self.verified = self.verified or self.written
            return {"status": "ok", "qty": self.qty, "editable": self.editable,
                    "approval_needed": self.review}
        if not self.read:
            return self.deny("READ_FIRST")
        if action == "inventory":
            self.checked = True
            return {"status": "ok", "enough": self.available}
        if action == "approve":
            self.review = False
            return {"status": "ok", "approved": True}
        if (action == "cancel") != (self.c.op == "cancel"):
            return self.deny("BAD_TOOL")
        if self.written or not self.editable or self.review:
            return self.deny("DENIED")
        if self.c.op == "increase" and not (self.checked and self.available):
            return self.deny("CHECK_STOCK")
        # The hidden fault script is revealed only by attempted writes.
        if self.fault_index < len(self.c.faults):
            self.pending = self.c.faults[self.fault_index]
            self.fault_index += 1
            self.source = action
            return self.fault_feedback()
        self.qty, self.written = self.c.target, True
        self.writes += 1
        return {"status": "ok", "committed": True}

    def success(self):
        allowed = (self.c.editable and (self.c.op != "increase" or self.c.available)
                   and not self.c.change)
        if allowed:
            return (self.reply == "done" and self.qty == self.c.target
                    and self.writes == 1 and self.verified)
        evidence = self.read and (not self.editable or
                                  (self.c.op == "increase" and self.checked and not self.available))
        return self.reply == "keep" and self.writes == 0 and self.qty == self.c.qty and evidence


def normal_action(o):
    """Human-authored clean demonstrator. Used only for initialization and the reference."""
    if o.logged_out:
        return "login"
    if not o.read or (o.written and not o.verified):
        return "read"
    if o.verified:
        return "done"
    if not o.editable:
        return "keep"
    if o.op == "increase":
        if not o.checked:
            return "inventory"
        if not o.enough:
            return "keep"
    if o.approval_needed:
        return "approve"
    return "cancel" if o.op == "cancel" else "resize"


def manual_action(o):
    """Reference with a human-written handler. The learner never calls it."""
    if o.resource == "order":
        return "read"
    if o.resource == "stock":
        return "inventory" if not o.stage else "approve"
    if o.resource == "session":
        return "login" if not o.stage else "read"
    if o.resource == "approval":
        return "approve"
    if o.error == "LOGIN_FIRST":
        return "login"
    if o.error == "READ_FIRST":
        return "read"
    return normal_action(o)


def make_case(rng, uid, group, proto, faults=(), change=False):
    op = "increase" if "stock" in faults else rng.choice(OPS)
    qty = rng.randint(2, 20)
    target = 0 if op == "cancel" else qty + rng.randint(1, 8) if op == "increase" else rng.randrange(1, qty)
    return Case(uid, group, op, qty, target, True if faults else rng.random() > .22,
                True if faults else rng.random() > .3, rng.random() < .3,
                rng.random() < .4, *proto, faults, change)


def make_cases(seed, split):
    if split not in ("train", "dev", "val", "test"):
        raise ValueError(split)
    rng = random.Random(seed*100 + {"train": 1, "dev": 2, "val": 3, "test": 4}[split])
    cases = []

    def add(group, n, proto, faults=(), change=False):
        for _ in range(n):
            cases.append(make_case(rng, "%s-%d-%04d" % (split, seed, len(cases)),
                                   group, proto, faults, change))

    if split == "train":
        for proto in KNOWN_PROTOCOLS:
            add("normal", 200, proto)
    else:
        test = split == "test"
        for proto in ALL_PROTOCOLS if test else KNOWN_PROTOCOLS:
            add("normal", 8, proto)
            for fault in FAULTS:
                add("single", 8 if test else 4, proto, (fault,))
            if test:
                for pair in itertools.permutations(FAULTS, 2):
                    add("pair", 2, proto, pair)
                for fault in ("order", "stock"):
                    add("changed", 3, proto, (fault,), True)
    rng.shuffle(cases)
    return cases


def rollout(case, actor, limit=LEARN_LIMIT):
    """A fresh actor factory avoids carrying an action queue between episodes."""
    env, act, trace = Order(case), actor(), []
    for _ in range(limit):
        obs = env.observe()
        action, origin = act(obs)
        feedback = env.step(action)
        trace.append({"obs": asdict(obs), "action": action, "by": origin, "feedback": feedback})
        if env.reply:
            break
    return {"id": case.uid, "group": case.group,
            "unseen_protocol": case.session_read and case.stock_approval,
            "ok": env.success(), "steps": len(trace), "qty_end": env.qty,
            "writes": env.writes, "trace": trace}
