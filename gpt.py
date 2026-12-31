"""One pre-norm decoder block, trained end to end using only NumPy."""
from itertools import product
from pathlib import Path
import numpy as np

TOKENS = 'abcdef|'
D, HEADS, LENGTH = 24, 3, 6
CHECKPOINT = Path(__file__).with_name('reverse_gpt.npz')

# Every triple appears once. Split before training, including repeated letters.
triples = np.array(list(product(range(6), repeat=3)))
rows = np.column_stack((triples, np.full(len(triples),6), triples[:,::-1]))
TEST, TRAIN = np.split(np.random.default_rng(19).permutation(rows), [36])


def initial(seed=7):
    rng = np.random.default_rng(seed)
    def matrix(n,m):
        return rng.standard_normal((n,m))/np.sqrt(n)
    return dict(token=matrix(len(TOKENS),D), position=matrix(LENGTH,D),
                qkv=matrix(D,3*D), out=matrix(D,D), up=matrix(D,4*D),
                down=matrix(4*D,D), readout=matrix(D,len(TOKENS)))


def norm(x):
    # Per token, without learnable gain or bias.
    centered = x-x.mean(-1,keepdims=True)
    inv = 1/np.sqrt((centered**2).mean(-1,keepdims=True)+1e-5)
    return centered*inv, inv


def norm_backward(dy,y,inv):
    return inv*(dy-dy.mean(-1,keepdims=True)-y*(dy*y).mean(-1,keepdims=True))


def softmax(z):
    w = np.exp(z-z.max(-1,keepdims=True))
    return w/w.sum(-1,keepdims=True)


def split_heads(x):
    b,t,d = x.shape
    return x.reshape(b,t,HEADS,d//HEADS).transpose(0,2,1,3)


def merge(x):
    b,h,t,d = x.shape
    return x.transpose(0,2,1,3).reshape(b,t,h*d)


def transpose(x):
    return x.swapaxes(-1,-2)


def attention(q,k,v):
    scores = q @ transpose(k) / np.sqrt(q.shape[-1])
    future = np.triu(np.ones(scores.shape[-2:],dtype=bool),1)
    weights = softmax(np.where(future,-np.inf,scores))
    return weights @ v, weights


def forward(p,ids,head=attention):
    if ids.ndim != 2 or not 1 <= ids.shape[1] <= LENGTH:
        raise ValueError('Expected a batch of 1 to 6 tokens per sequence')
    x = p['token'][ids]+p['position'][:ids.shape[1]]
    a,ia = norm(x)
    q,k,v = map(split_heads,np.split(a @ p['qkv'],3,axis=-1))
    values,w = head(q,k,v)
    h = merge(values)
    r = x+h @ p['out']
    b,ib = norm(r)
    u = np.maximum(0,b @ p['up'])
    c,ic = norm(r+u @ p['down'])
    cache = (a,ia,q,k,v,w,h,b,ib,u,c,ic)
    return c @ p['readout'], cache


def attention_backward(dvalues,q,k,v,w):
    # The row-wise softmax Jacobian is diag(w) - w w^T.
    dw = dvalues @ transpose(v)
    ds = w*(dw-(dw*w).sum(-1,keepdims=True))/np.sqrt(q.shape[-1])
    return ds @ k, transpose(ds) @ q, transpose(w) @ dvalues


def objective(p,batch,head=attention,back=attention_backward):
    """Mean next-token cross entropy over all positions and its gradients."""
    ids,y = batch[:,:-1],batch[:,1:]
    z,cache = forward(p,ids,head)
    a,ia,q,k,v,w,h,b,ib,u,c,ic = cache
    target = np.eye(len(TOKENS))[y]
    shifted = z-z.max(-1,keepdims=True)
    loss = (np.log(np.exp(shifted).sum(-1))-(target*shifted).sum(-1)).mean()
    dz = (softmax(z)-target)/y.size

    # Shared matrices accumulate contributions over batch and time.
    def outer(x,dy):
        return np.einsum('bti,btj->ij',x,dy)
    g = dict(readout=outer(c,dz))
    dr = norm_backward(dz @ p['readout'].T,c,ic)
    g['down'] = outer(u,dr)
    du = (dr @ p['down'].T)*(u>0)
    g['up'] = outer(b,du)
    dr = dr+norm_backward(du @ p['up'].T,b,ib)
    g['out'] = outer(h,dr)
    dq,dk,dv = back(split_heads(dr @ p['out'].T),q,k,v,w)
    dqkv = np.concatenate([merge(d) for d in (dq,dk,dv)],axis=-1)
    g['qkv'] = outer(a,dqkv)
    dx = dr+norm_backward(dqkv @ p['qkv'].T,a,ia)
    g['token'] = np.zeros_like(p['token'])
    np.add.at(g['token'],ids,dx)
    g['position'] = np.zeros_like(p['position'])
    g['position'][:ids.shape[1]] = dx.sum(0)
    return loss,g


def fit(p,steps=250,head=attention,back=attention_backward,verbose=False):
    """Adam updates in place. Each call starts a fresh optimiser."""
    rng = np.random.default_rng(23)
    m = {k:np.zeros_like(x) for k,x in p.items()}
    v = {k:np.zeros_like(x) for k,x in p.items()}
    for t in range(1,steps+1):
        batch = TRAIN[rng.integers(len(TRAIN),size=32)]
        _,grad = objective(p,batch,head,back)
        for k,g in grad.items():
            m[k] = .9*m[k]+.1*g
            v[k] = .999*v[k]+.001*g*g
            p[k] -= .005*(m[k]/(1-.9**t))/(np.sqrt(v[k]/(1-.999**t))+1e-8)
        if verbose and t in (1,25,50,100,steps):
            print(f'{t:3}  train NLL {objective(p,TRAIN,head,back)[0]:.4f}  '
                  f'held-out exact {accuracy(p,TEST,head):.1%}')
    return p


def generate(p,prompt,head=attention):
    # No target tokens enter this loop. Each prediction becomes the next input.
    ids = prompt.copy()
    for _ in range(3):
        logits,_ = forward(p,ids,head)
        ids = np.column_stack((ids,logits[:,-1].argmax(-1)))
    return ids


def accuracy(p,rows,head=attention):
    return (generate(p,rows[:,:4],head)==rows).all(1).mean()


def load(path=CHECKPOINT):
    with np.load(path,allow_pickle=False) as saved:
        return dict(saved)


def complete(p,prompt):
    if len(prompt)!=4 or prompt[-1]!='|' or any(c not in TOKENS[:-1] for c in prompt[:3]):
        raise ValueError('Use three letters from abcdef followed by |')
    ids = np.array([[TOKENS.index(c) for c in prompt]])
    return ''.join(TOKENS[i] for i in generate(p,ids)[0])


if __name__ == '__main__':
    p = initial()
    print(sum(x.size for x in p.values()), 'parameters')
    fit(p,verbose=True)
    np.savez(CHECKPOINT,**p)
    print('Saved',CHECKPOINT)
    for row in generate(p,TEST[:5,:4]):
        print(''.join(TOKENS[i] for i in row))
