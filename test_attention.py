import unittest
from unittest.mock import patch
import attention as a
import practice_attention as tasks


class AttentionTests(unittest.TestCase):
    def test_exercise(self):
        with patch.object(tasks, 'attend', a.attend):
            tasks.check()

    def test_leakage_control(self):
        params = a.train()
        for causal in (True,False):
            x,y = [a.probe(params,['coffee','is',word],causal)[0]
                   for word in ('tea','steam')]
            self.assertEqual(x[:2] == y[:2], causal)

    def test_prefix(self):
        x = [[1,2],[-1,3],[4,2]]
        out,_ = a.attend(x,x,x)
        for n in (1,2,3):
            self.assertEqual(out[:n], a.attend(x[:n],x[:n],x[:n])[0])


if __name__ == '__main__':
    unittest.main()
