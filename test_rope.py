import unittest
try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch,'Use uv sync --locked --extra text')
class RotaryTests(unittest.TestCase):
    def test_translation(self):
        from text_gpt import rotate
        q,k = torch.randn(2,2,4,8,16,dtype=torch.float64)
        def scores(offset):
            return rotate(q,offset) @ rotate(k,offset).transpose(-1,-2)
        torch.testing.assert_close(scores(0),scores(31))
        torch.testing.assert_close(q.norm(dim=-1),rotate(q,31).norm(dim=-1))

    def test_complex_reference(self):
        from text_gpt import rotate
        from practice_rope import check
        check(rotate)
        with self.assertRaises(ValueError):
            rotate(torch.ones(1,1,4,3))

    def test_relative_form(self):
        from text_gpt import rotate
        q,k = torch.randn(2,1,1,1,16,dtype=torch.float64)
        left = (rotate(q,11)*rotate(k,4)).sum()
        right = (q*rotate(k,-7)).sum()
        torch.testing.assert_close(left,right)

    def test_paired_decoder(self):
        from compare_positions import matched
        nets = matched(17,7)
        a,r = nets['absolute'],nets['rope']
        self.assertIsNone(r.position)
        for key,value in r.state_dict().items():
            torch.testing.assert_close(value,a.state_dict()[key])
        r.eval()
        ids = torch.randint(0,17,(2,14))
        torch.testing.assert_close(r(ids)[:,:8],r(ids[:,:8]))
        r(ids).square().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in r.parameters()))

    def test_export(self):
        from compare_positions import matched
        from export_positions import probe
        model = matched(256,7)['rope'].eval()
        data = probe(model,list(range(12)))
        self.assertLess(data['error'],1e-5)


if __name__ == '__main__':
    unittest.main()
