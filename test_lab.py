import unittest
import model as m
import train as t
import practice


class Lab(unittest.TestCase):
    def test_context(self):
        a,b = [m.fit(m.TRAIN,w) for w in (1,2)]
        self.assertAlmostEqual(m.predict(a[("is",)])["cold"],1.1/4.5)
        self.assertLess(m.loss(b,2),m.loss(a,1))
        self.assertNotIn(("hot",),a)
        self.assertEqual(m.generate(b,2),m.generate(b,2))

    def test_learning(self):
        q = m.predict(m.fit(m.TRAIN,1)[("is",)])
        for w,p in t.train().items():
            self.assertAlmostEqual(p,q[w],places=4)

    def test_exercise_contract(self):
        def followers(lines,prefix):
            return m.fit(lines,len(prefix)).get(prefix,m.Counter())
        from unittest.mock import patch
        with patch.multiple(practice,followers=followers,softmax=t.softmax,step=t.step):
            practice.check()


if __name__ == "__main__":
    unittest.main()
