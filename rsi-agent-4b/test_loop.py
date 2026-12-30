import unittest
from agent import instruction, prompt_for, rollout, execute, key_for, public_result
from world import Case, Order
from experiment import gate, propose, split, SEED


def make(faults=(), review=False):
    return Case("one","pilot","increase",4,7,True,True,False,review,False,True,faults)


def scripted(c, calls, mem=None):
    it = iter(calls)
    return rollout(c,0,"numeric",mem or {},lambda p:{"raw":next(it)})


class Tests(unittest.TestCase):
    def test_no_hidden_script(self):
        def prompt(c):
            return prompt_for(instruction(c),Order(c),[],"numeric",{"E27/0":"inventory"})[0]
        self.assertEqual(prompt(make()),prompt(make(("stock",))))
        self.assertNotIn("E27/0",prompt(make()))

    def test_argument_genuinely_controls_write(self):
        bad = scripted(make(),["read","inventory","resize 8","read","done"])
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["qty_end"],8)
        self.assertTrue(scripted(make(),["read","inventory","resize 7","read","done"])["ok"])

    def test_read_back_required(self):
        self.assertFalse(scripted(make(),["read","inventory","resize 7","done"])["ok"])

    def test_failed_attempt_yields_probe(self):
        fail = scripted(make(("stock",)),["read","inventory","resize 7","read","done"])
        rule=propose([fail],{},set())
        self.assertEqual(rule["action"],"inventory")
        self.assertEqual(rule["key"],"E27/0")
        self.assertEqual(rule["probes"][-1]["result"],"进展 E27/1")
        self.assertIsNone(propose([fail],{},{"E27/0"}))

    def test_advice_does_not_force_action(self):
        r=scripted(make(("stock",)),["read","inventory","resize 7","read","done"],
                   {"E27/0":"inventory"})
        self.assertEqual(r["trace"][3]["advice"],"inventory")
        self.assertEqual(r["trace"][3]["call"],"read")
        self.assertFalse(r["ok"])

    def test_two_stages(self):
        r=scripted(make(("stock",)),["read","inventory","resize 7","inventory","approve",
                    "resize 7","read","done"],{"E27/0":"inventory","E27/1":"approve"})
        self.assertTrue(r["ok"])
        self.assertEqual([x["advice"] for x in r["trace"][3:6]],["inventory","approve",None])

    def test_no_loss_gate(self):
        def rows(a,b,c=6):
            return [{"ok":a,"steps":c,"case":{"uid":"a"}},{"ok":b,"steps":6,"case":{"uid":"b"}}]
        old=rows(True,False)
        self.assertFalse(gate(old,rows(False,True))["accepted"])
        self.assertFalse(gate(old,old)["accepted"])
        self.assertTrue(gate(old,rows(True,False,5))["accepted"])
        self.assertTrue(gate(old,rows(True,True))["accepted"])

    def test_splits(self):
        s=set()
        dev,val,test=[split(name,SEED,s) for name in ("dev","val","test")]
        self.assertEqual((len(dev),len(val),len(test),len(s)),(15,27,56,98))
        self.assertTrue(all(len(c.faults)<2 and not c.change for c,_ in dev+val))
        self.assertEqual(sum(len(c.faults)==2 for c,_ in test),24)
        self.assertEqual(sum(c.change for c,_ in test),8)

if __name__=="__main__":
    unittest.main()
