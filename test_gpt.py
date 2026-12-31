import unittest
import tempfile
from pathlib import Path
import numpy as np
import gpt


class DecoderTests(unittest.TestCase):
    def test_prefix(self):
        p = gpt.initial()
        x = gpt.TRAIN[:3, :-1]
        z = gpt.forward(p,x)[0]
        for t in range(1, x.shape[1]):
            np.testing.assert_allclose(z[:,:t], gpt.forward(p,x[:,:t])[0], atol=1e-10)

    def test_gradients(self):
        p = gpt.initial()
        batch = gpt.TRAIN[:5]
        _, grad = gpt.objective(p,batch)
        rng = np.random.default_rng(42)
        for key,w in p.items():
            direction = rng.normal(size=w.shape)
            h = 1e-6
            plus,minus = [gpt.objective(dict(p,**{key:w+s*h*direction}),batch)[0]
                          for s in (1,-1)]
            self.assertAlmostEqual((plus-minus)/(2*h), (grad[key]*direction).sum(),
                                   places=6, msg=key)

    def test_learn(self):
        p = gpt.initial()
        before = gpt.objective(p,gpt.TRAIN)[0]
        gpt.fit(p)
        self.assertLess(gpt.objective(p,gpt.TRAIN)[0],before)
        self.assertFalse(set(map(tuple,gpt.TRAIN[:,:3])) & set(map(tuple,gpt.TEST[:,:3])))
        self.assertGreaterEqual(gpt.accuracy(p,gpt.TEST),.9)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'model.npz'
            np.savez(path,**p)
            np.testing.assert_array_equal(gpt.generate(gpt.load(path),gpt.TEST[:,:4]),
                                          gpt.generate(p,gpt.TEST[:,:4]))

    def test_practice_contract(self):
        import practice_gpt
        self.assertGreaterEqual(practice_gpt.check(gpt.attention,gpt.attention_backward),.9)

    def test_no_positions(self):
        # At the separator, permuting preceding tokens preserves the final
        # attention mixture in this single block when positions are removed.
        p = gpt.initial()
        p['position'].fill(0)
        z,_ = gpt.forward(p,np.array([[0,1,2,6],[2,1,0,6]]))
        np.testing.assert_allclose(z[0,-1],z[1,-1],atol=1e-10)


if __name__ == '__main__':
    unittest.main()
