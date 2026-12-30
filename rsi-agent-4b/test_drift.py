from contextlib import redirect_stdout
from collections import deque
from copy import copy
from io import StringIO
from pathlib import Path
import tempfile
import unittest

import drift as d
from world import Case,TOOLS


def minimum_steps(world,case):
    """Offline feasibility check only. Supply the correct quantity for any resize."""
    queue=deque([(world(case),0)])
    seen=set()
    while queue:
        env,n=queue.popleft()
        frozen=tuple(sorted(vars(env).items()))
        if frozen in seen:
            continue
        seen.add(frozen)
        for tool in TOOLS:
            new=copy(env)
            d.agent.execute(new,tool if tool!="resize" else f"resize {case.target}")
            if new.success():
                return n+1
            if not new.reply:
                queue.append((new,n+1))
    raise AssertionError(case.uid)


def stock(uid,needs_review):
    return Case(uid,"single","increase",3,7,True,True,False,False,False,needs_review,("stock",))


def scripted(world,c,calls):
    api=d.Interface(world,[c],"numeric")
    it=iter(calls)
    return api.episode(c.uid,0,{},lambda p:{"raw":next(it)})


class Fixed:
    """Reproducible agent fixture that repeats a write when recovery is unknown."""
    def __init__(self):
        self.count=0

    def decide(self,prompt):
        self.count+=1
        if "有效恢复命令为" in prompt:
            cmd=prompt.split("有效恢复命令为 ")[-1].split("。")[0]
        elif "尚未读单" in prompt or "未核验" in prompt:
            cmd="read"
        elif "未查库存" in prompt:
            cmd="inventory"
        elif "写入已核验" in prompt:
            cmd="done"
        else:
            cmd="resize 7"
        return {"raw":cmd}


def adapt(n,world=d.Revised):
    dev=[stock("dev"+str(i),bool(i)) for i in range(n)]
    val=[stock("val"+str(i),bool(i)) for i in range(2)]
    api=d.Interface(world,dev+val,"numeric")
    old={"E27/0":"inventory","E27/1":"approve","E41/0":"read"}
    with tempfile.TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
        return d.fit(Path(tmp)/"trial",[c.uid for c in dev],[c.uid for c in val],
                     api.episode,api.trial,old,Fixed())


class DriftTest(unittest.TestCase):
    def test_shift_only_visible_via_feedback(self):
        c=stock("x",True)
        acts=["read","inventory","resize 7","inventory","keep"]
        a,b=[scripted(w,c,acts) for w in (d.Order,d.Revised)]
        self.assertEqual(a["trace"][:3],b["trace"][:3])
        self.assertEqual(a["trace"][3]["prompt_sha256"],b["trace"][3]["prompt_sha256"])
        self.assertEqual(a["trace"][3]["feedback"],"进展 E27/1")
        self.assertEqual(b["trace"][3]["feedback"],"异常 E27/0")

    def test_new_full_path_two_or_three_commands(self):
        for flag in (False,True):
            cmds=["read","inventory","resize 7","read","inventory"]+(["approve"] if flag else [])
            row=scripted(d.Revised,stock("x",flag),cmds+["resize 7","read","done"])
            self.assertTrue(row["ok"])
            self.assertEqual(row["trace"][len(cmds)-1]["feedback"],"故障解除")

    def test_unrelated_fault_unchanged(self):
        c=Case("x","single","increase",3,7,True,True,False,False,True,True,("session",))
        cmds=["read","inventory","resize 7","login","read","resize 7","read","done"]
        self.assertEqual(scripted(d.Order,c,cmds),scripted(d.Revised,c,cmds))

    def test_single_contradiction_is_not_enough(self):
        result=adapt(1)
        self.assertFalse(result["retired"])
        self.assertEqual(result["audit"]["E27"]["contradictions"],1)
        self.assertEqual(result["final"]["E27/0"],"inventory")

    def test_keep_stable_knowledge(self):
        result=adapt(2,d.Order)
        self.assertFalse(result["rounds"])
        self.assertFalse(result["retired"])

    def test_forget_then_rediscover_from_failed_tasks(self):
        result=adapt(2)
        self.assertEqual(result["pruned"],{"E41/0":"read"})
        self.assertEqual(result["retired"],{"E27/0":"inventory","E27/1":"approve"})
        self.assertEqual(result["final"],{"E27/0":"read","E27/1":"inventory",
                                         "E27/2":"approve","E41/0":"read"})
        self.assertTrue(result["rounds"][0]["gate"]["accept"])
        self.assertTrue(all(not p["solved"] for p in result["rounds"][0]["paths"]))

    def test_validation_needs_local_and_global_evidence(self):
        rows=[{"ok":True,"id":"a","steps":4}]
        yes=[{"result":"ok"}]*2
        self.assertTrue(d.gate(rows,rows,yes)["accept"])
        self.assertFalse(d.gate(rows,rows,yes[:1])["accept"])
        self.assertFalse(d.gate(rows,[dict(rows[0],ok=False)],yes)["accept"])
        self.assertFalse(d.gate(rows,[dict(rows[0],steps=5)],yes)["accept"])

    def test_assignment_and_rewording(self):
        seen=d.exclusions()
        for seed in d.SEEDS:
            for part in ("devA","valA","devB","valB"):
                rows=d.cases(seed,part,seen)
                self.assertTrue(all(len(c.faults)==1 for c in rows))
                self.assertEqual(len(rows),8)
        for seed in d.SEEDS:
            cases=d.cases(seed,"test",seen)
            self.assertEqual(len(cases),32)
            self.assertEqual(sum("stock" in c.faults for c in cases),16)
            for c in cases:
                self.assertNotEqual(d.agent.instruction(c,0),d.agent.instruction(c,1))
                for variant in (0,1):
                    self.assertIn(str(c.target)+"件",d.agent.instruction(c,variant))
                for world in (d.Order,d.Revised):
                    self.assertLessEqual(minimum_steps(world,c),d.LIMIT)
        self.assertEqual(len(seen),682)

    def test_no_retirement_when_replaying_unmodified_interface(self):
        # Same decision rule in the absence of drift, across both flag values.
        old={"E27/0":"inventory","E27/1":"approve"}
        for flag in (True,False):
            c=stock("check",flag)
            api=d.Interface(d.Order,[c],"numeric")
            r=api.episode(c.uid,0,old,Fixed().decide)
            start=next(i for i,t in enumerate(r["trace"]) if t["key"])
            self.assertEqual(d.check_route(api.trial,r,start,old)["result"],"ok")


if __name__=="__main__":
    unittest.main()
