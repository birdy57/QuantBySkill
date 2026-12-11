import unittest

from progressive_selection import guarded_rank,short_adjustment_eligible,successive_halving,uniform


class ProgressiveSelectionTest(unittest.TestCase):
    def test_equal_block_cap_and_reference(self):
        calls=[]
        result=successive_halving([f"r{i}" for i in range(12)],"r11",lambda *a:calls.append(a),
                                  lambda name,_:int(name[1:]))
        self.assertEqual(result.cost,24)
        self.assertEqual([len(row["candidates"]) for row in result.rungs],[12,6,3])
        self.assertIn("r11",result.finalists)
        self.assertTrue(all(result.visits[name]==4 for name in result.finalists))

    def test_uniform_budget_deduplicates_before_evaluation(self):
        calls=[]
        self.assertEqual(uniform(["a","a","b"],lambda *a:calls.append(a),budget=8).cost,8)
        self.assertEqual(calls,[("a",4),("b",4)])
        with self.assertRaises(ValueError):
            uniform(["a","b","c"],lambda *a:calls.append(a),budget=8)

    def test_modes_reuse_guard_and_change_objective(self):
        base=dict(kl=.08,medical=.40,reading=.70)
        medical=dict(kl=.081,medical=.46,reading=.70)
        self.assertLess(guarded_rank("base","base",base,base,"universal"),guarded_rank("med","base",medical,base,"universal"))
        for mode in ("specialized","hybrid"):
            self.assertLess(guarded_rank("med","base",medical,base,mode),guarded_rank("base","base",base,base,mode))
            self.assertTrue(guarded_rank("med","base",dict(medical,reading=.60),base,mode)[0])

    def test_t_requires_comparable_parent_and_math(self):
        parent=dict(reading=.8,medical=.4,math=.7)
        self.assertFalse(short_adjustment_eligible(parent,None)[0])
        self.assertFalse(short_adjustment_eligible(dict(parent,math=.66),parent)[0])
        self.assertTrue(short_adjustment_eligible(dict(parent,math=.68),parent)[0])


if __name__=="__main__":
    unittest.main()
