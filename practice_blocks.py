"""Lab 12. Run in VSCodium. Implement the two operations and analyse their interaction."""
import torch


def rms(x,gain,eps):
    # Zhang & Sennrich §4, eq. 4. x is [batch, token, channel]. Normalise
    # each token across channels, using epsilon inside the square root.
    # gain has one learned value per channel. Keep all gradients connected.
    # Predict what happens for x = [2,2,2] and for a zero token.
    raise NotImplementedError('Implement RMS normalisation')


def gate(a,b):
    # Shazeer eq. 6. The projections have already been applied.
    # Use the first branch as a SiLU gate and the second as the signal.
    # Can the gate change the sign of a positive signal? Can it amplify it?
    raise NotImplementedError('Implement the SwiGLU product')


def interaction(a,b,c,d):
    # Inputs are losses in the order Layer/GELU, RMS/GELU, Layer/SwiGLU,
    # RMS/SwiGLU. Compute the RMS effect with SwiGLU minus the RMS effect
    # with GELU. Predict d assuming no interaction, then compare with d.
    raise NotImplementedError('Return the signed difference of differences')


def check(normalise,combine,contrast):
    # PyTorch's built-in operations supply independent numerical references.
    from torch.nn import functional as F
    x = torch.tensor([[[0.,0.,0.],[2.,2.,2.],[-1.,0.,3.]]],
                     dtype=torch.float64,requires_grad=True)
    gain = torch.tensor([.1,1.,2.],dtype=x.dtype,requires_grad=True)
    b = torch.tensor([-.2,.5,1.],dtype=x.dtype).expand_as(x).clone().requires_grad_()
    def verify(actual,expected,inputs):
        torch.testing.assert_close(actual,expected)
        grad = lambda y: torch.autograd.grad(y.sum(),inputs)
        torch.testing.assert_close(grad(actual),grad(expected))
    verify(normalise(x,gain,1e-5),F.rms_norm(x,(3,),gain,1e-5),(x,gain))
    print('RMSNorm values and gradients passed.')
    verify(combine(x,b),F.silu(x)*b,(x,b))
    print('SwiGLU values and gradients passed.')
    assert contrast(6,5,4,3)==0 and contrast(6,5,4,2)==-1
    print('Interaction sign passed.')


if __name__ == '__main__':
    check(rms,gate,interaction)
    from compare_blocks import compare,ROOT
    folder = ROOT/'practice_runs'
    folder.mkdir(exist_ok=True)
    runs = compare(folder=folder,rms_fn=rms,gate_fn=gate)
    for run in runs:
        scores = [c['history'][-1][1] for c in run['cells']]
        print('Seed',run['seed'],'interaction',interaction(*scores))
