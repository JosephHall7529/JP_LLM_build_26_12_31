import unittest
try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch,'Use uv sync --locked --extra text')
class FactorialTests(unittest.TestCase):
    def test_cells(self):
        from compare_blocks import models
        cells = list(models(384,7))
        self.assertEqual(len(cells),4)
        for config,net in cells:
            x = torch.randint(0,384,(2,11))
            net.eval()
            torch.testing.assert_close(net(x)[:,:4],net(x[:,:4]))
            net(x).square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
            for name,w in net.named_parameters():
                if '.ff.' not in name:
                    torch.testing.assert_close(w,cells[0][1].state_dict()[name])

    def test_paired_initialisation(self):
        from compare_blocks import models
        from block_ops import RMSNorm,SwiGLU
        cells = list(models(384,17))
        for config,net in cells:
            counts = lambda kind: sum(isinstance(m,kind) for m in net.modules())
            self.assertEqual(counts(RMSNorm),5*config['rmsnorm'])
            self.assertEqual(counts(SwiGLU),2*config['swiglu'])
        for i in (0,2):
            left = cells[i][1].state_dict()
            for k,v in cells[i+1][1].state_dict().items():
                torch.testing.assert_close(left[k],v)
        sizes = [sum(w.numel() for w in net.parameters()) for _,net in cells]
        self.assertLess(max(sizes)/min(sizes),1.005)

    def test_practice(self):
        from block_ops import rms,gate
        from compare_blocks import effects
        from practice_blocks import check
        check(rms,gate,lambda *scores: effects(scores)['interaction'])
        self.assertEqual(effects([6,5,4,2]),dict(norm=-1.5,ff=-2.5,interaction=-1))

    def test_checkpoint_roundtrip(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from compare_blocks import compare
        from generate_blocks import samples
        data = ('alice was a rabbit. '*100,'alice was a rat. '*30)
        with TemporaryDirectory() as d, patch('compare_blocks.corpus',return_value=data), patch('compare_blocks.MERGES',4):
            run = compare(steps=1,seeds=[7],folder=Path(d))[0]
            texts = samples(Path(d))
            self.assertEqual(list(texts),[c['name'] for c in run['cells']])
            self.assertTrue(all(s.startswith('alice was ') for s in texts.values()))


if __name__ == '__main__':
    unittest.main()
