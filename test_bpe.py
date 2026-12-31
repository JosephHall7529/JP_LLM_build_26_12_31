import unittest
from bpe import BytePairs


class CodecTests(unittest.TestCase):
    def test_roundtrip(self):
        codec = BytePairs.fit('Alice saw Alice',8)
        for text in ('','Alice saw Alice','a🙂 → β','\x00\n'):
            self.assertEqual(codec.decode(codec.encode(text)),text)

    def test_repeat_and_tie(self):
        self.assertEqual(BytePairs.fit('aaaaa',1).encode('aaaaa'),[256,256,97])
        self.assertEqual(BytePairs.fit('abbabba',1).rules,[(97,98)])

    def test_replay(self):
        codec = BytePairs.fit('abcabc abcabc',6)
        self.assertEqual(codec.encode('abcabc'),BytePairs(codec.rules).encode('abcabc'))

    def test_exercise(self):
        from bpe import learn
        from practice_bpe import check
        check(learn)


try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch,'Run uv sync --locked --extra text for the decoder')
class IntegrationTests(unittest.TestCase):
    def test_partial_bytes(self):
        from generate_tokens import allowed
        codec = BytePairs([])
        self.assertFalse(allowed(codec,b'',0)[240])
        self.assertTrue(allowed(codec,b'',3)[240])
        self.assertTrue(allowed(codec,b'\xf0\x9f\x99',0)[130])
        self.assertFalse(allowed(codec,b'\xf0\x9f\x99',0)[97])

    def test_comparison(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        from compare_tokens import compare
        from generate_tokens import sample
        import math
        train = 'alice was a rabbit. '*100
        valid = 'alice was a rat. '*30
        with TemporaryDirectory() as d, patch('compare_tokens.corpus',return_value=(train,valid)), patch('compare_tokens.MERGES',4):
            result = compare(steps=1,folder=Path(d))
            for run in result['runs']:
                path = Path(d)/('lab10_'+run['name']+'.pt')
                self.assertTrue(sample(path,count=10).startswith('alice was '))
                ck = torch.load(path,weights_only=True,map_location='cpu')
                bits = ck['history'][-1][1]*run['targets']/math.log(2)
                self.assertAlmostEqual(run['curve'][-1][1],bits/len(valid[1:].encode()))
                if run['name']=='bpe':
                    self.assertEqual(ck['rules'],BytePairs.fit(train,4).rules)


if __name__ == '__main__':
    unittest.main()
