"""Lab 12. The two functions are also the practice interface."""
import torch
from torch import nn
from torch.nn import functional as F


def rms(x,gain,eps):
    scale = torch.rsqrt(x.square().mean(dim=-1,keepdim=True)+eps)
    return x*scale*gain


def gate(a,b):
    return F.silu(a)*b


class RMSNorm(nn.Module):
    def __init__(self,width,fn=rms):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.fn = fn

    def forward(self,x):
        return self.fn(x,self.weight,1e-5)


class SwiGLU(nn.Module):
    def __init__(self,width,fn=gate):
        super().__init__()
        # Three weight matrices instead of two. 3*d*h approximately equals 8*d*d.
        hidden = round(8*width/3)
        self.branches = nn.Linear(width,2*hidden)
        self.down = nn.Linear(hidden,width)
        self.fn = fn

    def forward(self,x):
        a,b = self.branches(x).chunk(2,dim=-1)
        return self.down(self.fn(a,b))
