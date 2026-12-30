import unittest
from unittest.mock import patch
import agent
import multistep as m
from world import Case


def episode(second=True,mem=None,ignore=False):
    case=Case("example","single","increase",2,7,True,True,False,False,False,second,("stock",))
    acts=["read","inventory","resize 7","inventory"]
    if second:
        acts+=["read","done"] if ignore else ["approve"]
    it=iter(acts+["resize 7","read","done"])
    with patch.object(agent,"prompt_for",m.conditional_prompt):
        return agent.rollout(case,0,"numeric",mem or {},lambda prompt:{"raw":next(it)})


class MultiStep(unittest.TestCase):
    def setUp(self):
        self.r=episode()
        self.candidate=m.discover([self.r],[self.r],{})[0]
        self.rule=self.candidate["rule"]

    def test_can_learn_from_an_already_solved_transition(self):
        self.assertTrue(self.r["ok"])
        self.assertEqual(self.rule,dict(start="E27/0",first="inventory",stage="E27/1",second="approve"))
        self.assertEqual(len(self.candidate["probes"]),4)
        self.assertEqual(self.candidate["validation_replays"][0]["result"],"故障解除")

    def test_ignores_hidden_mapping_and_relearns_changed_protocol(self):
        # Alter the interface behind the agent. A literal code-to-action table would fail.
        orig=agent.execute
        def new_protocol(env,call):
            if env.observe().stage==1:
                call={"login":"approve","approve":"login"}.get(call,call)
            return orig(env,call)
        with patch.object(agent,"execute",new_protocol):
            candidate=m.discover([self.r],[self.r],{})[0]
        self.assertEqual(candidate["rule"]["second"],"login")

    def test_never_queue_a_second_command_if_recovered(self):
        r=episode(False,m.policy({},[self.rule]))
        self.assertTrue(r["ok"])
        self.assertFalse(any(t["advice"] for t in r["trace"]))
        self.assertIsNone(m.match(["read → 进展 E27/1\n"],"E27/1",[self.rule]))
        self.assertIsNone(m.match(["inventory → 进展 E27/1\n"],"E63/1",[self.rule]))

    def test_preserve_existing_stage_policy(self):
        self.assertEqual(m.discover([self.r],[self.r],{"E27/1":"approve"}),[])

    def test_advice_is_not_an_automatic_execution(self):
        r=episode(True,m.policy({},[self.rule]),ignore=True)
        self.assertFalse(r["ok"])
        self.assertEqual([t["advice"] for t in r["trace"]],[None]*4+["approve",None])
        self.assertEqual(r["trace"][4]["call"],"read")

    def test_strict_and_tied_criteria(self):
        rows=[self.r]
        self.assertFalse(m.choose(rows,rows,self.candidate,True)["accept"])
        self.assertTrue(m.choose(rows,rows,self.candidate,False)["accept"])
        failure=[dict(self.r,ok=False)]
        for strict in (True,False):
            self.assertFalse(m.choose(rows,failure,self.candidate,strict)["accept"])
            self.assertTrue(m.choose(failure,rows,self.candidate,strict)["accept"])
            for bad in ([],[{"result":"未恢复"}]):
                self.assertFalse(m.choose(failure,rows,{"validation_replays":bad},strict)["accept"])

    def test_equal_prefix_shared_only_within_task(self):
        class Dummy:
            def __init__(self):
                self.calls=0
            def decide(self,p):
                self.calls+=1
                return {"raw":"keep"}
        model=Dummy()
        for _ in range(2):
            r=m.paired(Case(**self.r["case"]),0,"numeric",{a:{} for a in m.ARMS},model)
            self.assertNotIn("cache_hit",r["original"]["trace"][0]["llm"])
            self.assertTrue(r["sequence"]["trace"][0]["llm"]["cache_hit"])
        self.assertEqual(model.calls,2)

    def test_no_repeated_full_scenarios(self):
        seen=m.prior()
        for seed in m.SEEDS:
            for part in ("dev","val"):
                self.assertTrue(all(len(c.faults)<2 for c,v in m.ex.split(part,seed,seen)))
        for seed in m.SEEDS:
            self.assertEqual(len(m.ex.split("test",seed,seen)),56)
        self.assertEqual(len(seen),294+98*len(m.SEEDS))


if __name__=="__main__":
    unittest.main()
