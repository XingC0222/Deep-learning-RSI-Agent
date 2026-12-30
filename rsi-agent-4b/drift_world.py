"""Fifth study: a local simulated stock API changes while existing callers stay fixed."""
import random
from dataclasses import asdict

import experiment as ex
import multistep as prev
from world import ALL_PROTOCOLS, FAULTS, Order, TOOLS, make_case

SEEDS=(51001,51002,51003)
LIMIT=14


class Revised(Order):
    """After a stock conflict the new API requires re-reading the order before requesting stock."""
    def step(self,action):
        if self.pending!="stock" or action in ("done","keep"):
            return super().step(action)
        if action not in TOOLS or self.reply:
            raise ValueError("Invalid action or already terminated")
        if self.stage==0:
            if action!="read":
                return self.fault_feedback()
            self.stage=1
            return self.fault_feedback("progress")
        # Run the unchanged stock subprotocol and translate its public stage number.
        self.stage-=1
        reply=super().step(action)
        if self.pending:
            self.stage+=1
            reply["stage"]=self.stage
        return reply


def exclusions():
    seen=prev.prior()
    for seed in prev.SEEDS:
        for part in ("dev","val"):
            ex.split(part,seed,seen)
    for seed in prev.SEEDS:
        ex.split("test",seed,seen)
    assert len(seen)==490
    return seen


def cases(seed,part,seen):
    """Full scenarios disjoint from studies 1-4. Only quantity edits are paired."""
    rng=random.Random(seed*100+{"devA":1,"valA":2,"devB":3,"valB":4,"test":5}[part])
    items=[]
    def add(proto,faults,change=False):
        label="changed" if change else ("normal","single","pair")[len(faults)]
        for _ in range(10000):
            c=make_case(rng,f"{part}-{seed}-{len(items):03d}",label,proto,faults,change)
            signature=tuple(asdict(c).values())[2:]
            if c.op!="cancel" and signature not in seen:
                seen.add(signature)
                items.append(c)
                return
        raise RuntimeError("Unable to draw a new scenario")
    if part!="test":
        for j,f in enumerate(FAULTS):
            add((False,False),(f,))
            add(((True,False),(False,True))[j%2],(f,))
    else:
        for i,proto in enumerate(ALL_PROTOCOLS):
            other=("order","session","approval")
            a,b=other[(i+seed)%3],other[(i+seed+1)%3]
            add(proto,("stock",))
            add(proto,("stock",),True)
            add(proto,("stock",a))
            add(proto,(b,"stock"))
            add(proto,())
            add(proto,(a,))
            add(proto,(b,))
            add(proto,(a,b))
    rng.shuffle(items)
    return items
