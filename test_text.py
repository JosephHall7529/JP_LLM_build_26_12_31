import unittest
try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch, 'Run uv sync --locked --extra text for Labs 07–09')
class TextTests(unittest.TestCase):
    def test_prefix(self):
        import text_gpt as g
        net = g.Decoder(12).eval()
        x = torch.randint(0,12,(2,17))
        torch.testing.assert_close(net(x)[:,:9],net(x[:,:9]))

    def test_split(self):
        import text_gpt as g
        vocab,train,val = g.prepare('abcabc','abd')
        self.assertNotIn('d',vocab)
        self.assertEqual(val[-1].item(),0)
        self.assertEqual(len(train),6)

    def test_sampling(self):
        from generate_text import distribution
        from practice_text import check
        check(distribution)
        for k in (0,1,3):
            p = distribution(torch.tensor([-torch.inf,2.,4.,3.]),.2,k,.95)
            self.assertEqual(p[0],0)
            self.assertAlmostEqual(p.sum().item(),1,places=6)

    def test_evaluation_tail(self):
        import text_gpt as g
        net = g.Decoder(7,context=4).eval()
        stream = torch.arange(12)%7
        expected = sum(g.loss(net,stream[i:i+5][None]).item()*min(4,11-i)
                       for i in range(0,11,4))/11
        self.assertAlmostEqual(g.evaluate(net,stream),expected,places=5)

    def test_checkpoint_and_generation(self):
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        import text_gpt as g
        from generate_text import generate
        with tempfile.TemporaryDirectory() as d, patch.object(g,'corpus',return_value=('abc'*80,'abc'*28)), patch.object(g,'BOOK',Path(__file__)):
            path = Path(d)/'test.pt'
            model,vocab = g.train(steps=2,save=path)
            loaded,symbols = g.load(path)
            prompt = 'abc'*24
            self.assertEqual(generate(model,vocab,prompt,count=8),
                             generate(loaded,symbols,prompt,count=8))
            self.assertEqual(generate(loaded,symbols,prompt,count=2,top_k=1),
                             generate(loaded,symbols,prompt,count=2,top_k=1,seed=91))


if __name__ == '__main__':
    unittest.main()
