"""Labs 07–08. Run this file to train a character decoder in VSCodium."""
from pathlib import Path
from urllib.request import urlopen
import hashlib
import math
import torch
from torch import nn
from block_ops import RMSNorm, SwiGLU, rms, gate
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
BOOK = ROOT / 'alice.txt'
SAVE = ROOT / 'alice_gpt.pt'
URL = 'https://www.gutenberg.org/cache/epub/11/pg11.txt'
STEPS, BATCH = 4000, 16
CONFIG = dict(context=64, width=64, heads=4, layers=2, dropout=0.1)


def corpus():
    raw = BOOK.read_bytes() if BOOK.exists() else urlopen(URL,timeout=30).read()
    text = raw.decode('utf-8-sig').replace('\r\n','\n')
    start = text.index('\nCHAPTER I.\n')
    split = text.index('\nCHAPTER XI.\n',start)
    end = text.index('\nTHE END\n',split)
    if not BOOK.exists():
        BOOK.write_bytes(raw)
    def clean(s):
        return ' '.join(s.lower().split())
    return clean(text[start:split]),clean(text[split:end])


def prepare(train,valid):
    # ID zero represents characters absent from training.
    vocab = '�'+''.join(sorted(set(train)-{'�'}))
    ids = {c:i for i,c in enumerate(vocab)}
    def encode(s):
        return torch.tensor([ids.get(c,0) for c in s],dtype=torch.long)
    return vocab,encode(train),encode(valid)


def device():
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def rotate(x,offset=0):
    """RoFormer §3.2, adjacent pairs in (batch, head, token, channel)."""
    d = x.size(-1)
    if d % 2:
        raise ValueError('Rotary heads require an even width')
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    pairs = torch.arange(0,d,2,device=x.device,dtype=dtype)
    frequency = 10000.0 ** (-pairs/d)
    positions = torch.arange(x.size(-2),device=x.device,dtype=dtype)+offset
    angle = positions[:,None]*frequency
    c,s = angle.cos().to(x.dtype),angle.sin().to(x.dtype)
    a,b = x[...,0::2],x[...,1::2]
    return torch.stack((a*c-b*s,a*s+b*c),dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self,width,heads,dropout,rotation=None,norm=nn.LayerNorm,swiglu=False,gate_fn=gate):
        super().__init__()
        if width % heads:
            raise ValueError('Width must be divisible by head count')
        self.rotation = rotation
        self.heads = heads
        self.ln1 = norm(width)
        self.qkv = nn.Linear(width,3*width)
        self.out = nn.Sequential(nn.Linear(width,width),nn.Dropout(dropout))
        if swiglu:
            self.ff = nn.Sequential(norm(width),SwiGLU(width,gate_fn),nn.Dropout(dropout))
        else:
            self.ff = nn.Sequential(norm(width),nn.Linear(width,4*width),
                                    nn.GELU(),nn.Linear(4*width,width),nn.Dropout(dropout))

    def forward(self,x):
        b,t,d = x.shape
        # Same causal operation as practice_gpt.py, now with automatic gradients.
        q,k,v = self.qkv(self.ln1(x)).reshape(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4)
        if self.rotation is not None:
            q,k = self.rotation(q),self.rotation(k)
        h = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x+self.out(h.transpose(1,2).reshape(b,t,d))
        return x+self.ff(x)


class Decoder(nn.Module):
    def __init__(self,size,context=64,width=64,heads=4,layers=2,dropout=.1,position_mode="absolute",
                 rotation=rotate,rmsnorm=False,swiglu=False,rms_fn=rms,gate_fn=gate):
        super().__init__()
        self.context = context
        self.token = nn.Embedding(size,width)
        if position_mode not in ('absolute','rope'):
            raise ValueError('Choose absolute or rope')
        self.position = nn.Embedding(context,width) if position_mode=='absolute' else None
        rotation = rotation if position_mode=='rope' else None
        norm = (lambda d: RMSNorm(d,rms_fn)) if rmsnorm else nn.LayerNorm
        self.blocks = nn.Sequential(*(Block(width,heads,dropout,rotation,norm,swiglu,gate_fn)
                                      for _ in range(layers)))
        self.readout = nn.Sequential(norm(width),nn.Linear(width,size))

    def forward(self,ids):
        x = self.token(ids)
        if self.position is not None:
            x = x+self.position(torch.arange(ids.size(1),device=ids.device))
        return self.readout(self.blocks(x))


def loss(net,windows):
    logits = net(windows[:,:-1])
    return F.cross_entropy(logits.flatten(0,1),windows[:,1:].flatten())


@torch.no_grad()
def evaluate(net,data):
    # Every target after the first token is scored exactly once.
    net.eval()
    n = net.context
    windows = data.unfold(0,n+1,n)
    total = sum(loss(net,w).item()*len(w)*n for w in windows.split(32) if len(w))
    tail = (len(data)-1)%n
    if tail:
        total += loss(net,data[-tail-1:][None]).item()*tail
    return total/(len(data)-1)


def train(steps=STEPS,save=SAVE):
    torch.manual_seed(7)
    dev = device()
    if dev == 'cpu':
        torch.set_num_threads(2)
    vocab,data,val = prepare(*corpus())
    data,val = data.to(dev),val.to(dev)
    net = Decoder(len(vocab),**CONFIG).to(dev)
    history = optimise(net,data,val,steps)
    torch.save(dict(weights=net.state_dict(),config=CONFIG,vocab=vocab,history=history,
                    source=hashlib.sha256(BOOK.read_bytes()).hexdigest()),save)
    return net.eval(),vocab


def optimise(net,data,val,steps):
    """Shared optimiser for character and byte-pair runs."""
    dev = data.device
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    print(dev, sum(p.numel() for p in net.parameters()),'parameters',
          len(data),'train',len(val),'validation',net.token.num_embeddings,'symbols')
    history = []
    rng = torch.Generator().manual_seed(23)
    for step in range(steps+1):
        if step in (0,100,300,600,1200,2400,steps):
            nll = evaluate(net,val)
            history.append((step,nll))
            print(f'{step:5} validation {nll:.4f} nats/token, perplexity {math.exp(nll):.3f}')
        if step == steps:
            break
        net.train()
        starts = torch.randint(len(data)-net.context,(BATCH,),generator=rng).to(dev)
        batch = data[starts[:,None]+torch.arange(net.context+1,device=dev)]
        opt.zero_grad(set_to_none=True)
        objective = loss(net,batch)
        objective.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
    return history


def load(path=SAVE,dev='cpu'):
    if not path.exists():
        raise FileNotFoundError('Run text_gpt.py first to train the model.')
    ck = torch.load(path,weights_only=True,map_location='cpu')
    net = Decoder(len(ck['vocab']),**ck['config'])
    net.load_state_dict(ck['weights'])
    return net.to(dev).eval(),ck['vocab']


if __name__ == '__main__':
    train()
