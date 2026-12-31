"""Lab 11. Implement the rotation used in every head of the BPE decoder."""
import torch


def rotate(x,offset=0):
    # Su et al., RoFormer, §3.2.2, equations 14–16 (arXiv PDF p. 5).
    # x has shape [batch, heads, time, d]. Return the same shape and dtype.
    # Treat neighbouring channels as real and imaginary parts. For zero-based
    # pair j, rotate by (offset + token index) * 10000**(-2*j/d) radians.
    # Derive the two output components from complex multiplication.
    # Form a [time,d/2] angle grid on x.device and broadcast over batch
    # and heads. Preserve the gradient path. Why is the order of pairs
    # important even though any uniform rotation preserves vector length?
    raise NotImplementedError('Implement rotary position encoding')


def check(fn):
    # Independent complex-number reference catches swapped axes and signs.
    x = torch.linspace(-1,1,2*4*9*16,dtype=torch.float64).view(2,4,9,16)
    x.requires_grad_()
    z = torch.view_as_complex(x.reshape(2,4,9,8,2))
    t = torch.arange(5,14,dtype=x.dtype)[:,None]
    phase = t*10000**(-torch.arange(8,dtype=x.dtype)/8)
    expected = torch.view_as_real(z*torch.exp(1j*phase)).flatten(-2)
    result = fn(x,5)
    torch.testing.assert_close(result,expected)
    def derivative(y):
        return torch.autograd.grad(y.sum(),x)[0]
    torch.testing.assert_close(derivative(result),derivative(expected))
    print('Values and gradients match the complex representation.')


if __name__ == '__main__':
    check(rotate)
    from compare_positions import compare, ROOT
    folder = ROOT/'practice_runs'
    folder.mkdir(exist_ok=True)
    compare(rotation=rotate,folder=folder)
