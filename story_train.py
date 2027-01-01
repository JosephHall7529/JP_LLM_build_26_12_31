"""Labs 13–14: train our GPT from random weights, benchmark, and resume."""
from dataclasses import asdict, dataclass
from pathlib import Path
import math
import time
import hashlib
import inspect
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from story_data import DATA, ROOT, verify, digest
from text_gpt import Decoder, device

RUN = ROOT/'story_run'
# Edit these in VSCodium. A limit is applied between updates.
SESSION_SECONDS = 180
THREADS = 4
DEVICE = None  # Set "cpu" to resume the distributed CPU pilot; None auto-selects.


@dataclass(frozen=True)
class Config:
    width: int = 256
    heads: int = 4
    layers: int = 6
    context: int = 256
    dropout: float = 0.
    batch: int = 4
    accumulate: int = 2
    peak_lr: float = .001
    min_lr: float = .0001
    warmup: int = 100
    total_steps: int = 5000
    seed: int = 7
    beta2: float = .99
    weight_decay: float = .1
    eval_batches: int = 8


def model(size,cfg):
    net = Decoder(size,context=cfg.context,width=cfg.width,heads=cfg.heads,
                  layers=cfg.layers,dropout=cfg.dropout,position_mode='rope',
                  rmsnorm=False,swiglu=True)
    net.readout[-1].weight = net.token.weight
    # Initialise each distinct parameter once, including the tied table.
    for name,p in net.named_parameters():
        if p.ndim >= 2:
            nn.init.normal_(p,std=.02)
        elif name.endswith('bias'):
            nn.init.zeros_(p)
        else:
            nn.init.ones_(p)
    return net


def rate(step,cfg):
    """Step is zero-based; warmup reaches peak on update warmup."""
    if step < cfg.warmup:
        return cfg.peak_lr*(step+1)/cfg.warmup
    f = min(1.,(step-cfg.warmup)/max(1,cfg.total_steps-1-cfg.warmup))
    return cfg.min_lr+(cfg.peak_lr-cfg.min_lr)*.5*(1+math.cos(math.pi*f))


def batch(data,cfg,rng,dev):
    if len(data)<=cfg.context:
        raise ValueError('Split too short for context')
    starts=torch.randint(len(data)-cfg.context,(cfg.batch,),generator=rng)
    windows=data[starts[:,None]+torch.arange(cfg.context+1)]
    return windows[:,:-1].to(dev),windows[:,1:].to(dev)


def accumulated_loss(net,batches):
    total=0.
    for x,y in batches:
        loss=F.cross_entropy(net(x).flatten(0,1),y.flatten())
        (loss/len(batches)).backward()
        total+=loss.detach().item()/len(batches)
    return total


def update(net,opt,data,cfg,rng,step,dev,schedule=rate,accumulation=accumulated_loss):
    lr=schedule(step,cfg)
    for group in opt.param_groups:
        group['lr']=lr
    net.train()
    opt.zero_grad(set_to_none=True)
    windows=[batch(data,cfg,rng,dev) for _ in range(cfg.accumulate)]
    total=accumulation(net,windows)
    norm=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return total,lr,float(norm)


def optimiser(net,cfg):
    decay,no_decay=[],[]
    for p in net.parameters():
        (decay if p.ndim>=2 else no_decay).append(p)
    return torch.optim.AdamW([dict(params=decay,weight_decay=cfg.weight_decay),
                             dict(params=no_decay,weight_decay=0.)],
                             lr=cfg.peak_lr,betas=(.9,cfg.beta2))


@torch.no_grad()
def evaluate(net,data,cfg,dev):
    net.eval()
    rng=torch.Generator().manual_seed(420)
    losses=[]
    for _ in range(cfg.eval_batches):
        x,y=batch(data,cfg,rng,dev)
        losses.append(F.cross_entropy(net(x).flatten(0,1),y.flatten()).item())
    return sum(losses)/len(losses)


def synchronise(dev):
    if dev=='cuda': torch.cuda.synchronize()
    if dev=='mps': torch.mps.synchronize()


def setup(folder,cfg,dev):
    info=verify(folder)
    train,valid=[torch.from_numpy(np.load(folder/f'{s}.npy').astype('int64')) for s in ('train','valid')]
    if min(len(train),len(valid))<=cfg.context:
        raise ValueError('Split shorter than context')
    torch.manual_seed(cfg.seed)
    net=model(info['vocab'],cfg).to(dev)
    return info,train,valid,net,optimiser(net,cfg),torch.Generator().manual_seed(cfg.seed+16)


def benchmark(folder=DATA,cfg=Config(),dev=None,steps=4):
    dev=dev or device()
    if dev=='cpu': torch.set_num_threads(THREADS)
    info,train,_,net,opt,rng=setup(folder,cfg,dev)
    update(net,opt,train,cfg,rng,0,dev)
    synchronise(dev)
    start=time.perf_counter()
    for i in range(steps): update(net,opt,train,cfg,rng,i+1,dev)
    synchronise(dev)
    elapsed=time.perf_counter()-start
    return dict(device=dev,threads=torch.get_num_threads(),torch=str(torch.__version__),
                parameters=sum(p.numel() for p in net.parameters()),
                tokens_per_update=cfg.batch*cfg.context*cfg.accumulate,
                measured_updates=steps,seconds=elapsed,
                tokens_per_second=steps*cfg.batch*cfg.context*cfg.accumulate/elapsed)


def state_rng(dev):
    out={'cpu':torch.get_rng_state()}
    if dev=='cuda': out['cuda']=torch.cuda.get_rng_state_all()
    if dev=='mps': out['mps']=torch.mps.get_rng_state()
    return out


def restore_rng(state,dev):
    torch.set_rng_state(state['cpu'])
    if dev=='cuda': torch.cuda.set_rng_state_all(state['cuda'])
    if dev=='mps': torch.mps.set_rng_state(state['mps'])


def train(folder=DATA,run=RUN,cfg=Config(),seconds=SESSION_SECONDS,stop_step=None,dev=None,
          schedule=rate,interval=25,resume=True,accumulation=accumulated_loss):
    dev=dev or device()
    if dev=='cpu': torch.set_num_threads(THREADS)
    run.mkdir(parents=True,exist_ok=True)
    info,data,val,net,opt,rng=setup(folder,cfg,dev)
    checkpoint=run/'checkpoint.pt'
    identity=digest(folder/'manifest.json')
    schedule_sha=hashlib.sha256(inspect.getsource(schedule).encode()).hexdigest()
    accumulation_sha=hashlib.sha256(inspect.getsource(accumulation).encode()).hexdigest()
    # Resume is restricted to the same device type and schedule.
    step=0
    history=[]
    if checkpoint.exists():
        if not resume: raise FileExistsError('Choose a fresh run directory')
        ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if ck['config']!=asdict(cfg) or ck['data_sha256']!=identity or ck['device']!=dev or ck['schedule_sha']!=schedule_sha:
            raise ValueError('Config, data or device changed; choose a fresh run')
        if ck.get('accumulation_sha',accumulation_sha if accumulation is accumulated_loss else None)!=accumulation_sha:
            raise ValueError('Accumulation implementation changed; choose a fresh run')
        net.load_state_dict(ck['weights'])
        opt.load_state_dict(ck['optimizer'])
        rng.set_state(ck['sampler'])
        restore_rng(ck['rng'],dev)
        step,history=ck['step'],ck['history']
    end=min(cfg.total_steps,stop_step if stop_step is not None else cfg.total_steps)
    def save():
        tmp=checkpoint.with_suffix('.tmp')
        torch.save(dict(weights=net.state_dict(),optimizer=opt.state_dict(),
                        config=asdict(cfg),data_sha256=identity,device=dev,
                        vocab=info['vocab'],step=step,history=history,schedule_sha=schedule_sha,accumulation_sha=accumulation_sha,
                        sampler=rng.get_state(),rng=state_rng(dev)),tmp)
        tmp.replace(checkpoint)
        (run/'metrics.json').write_text(json.dumps(history,indent=2))
    def report(train_loss=None,lr=None):
        value=evaluate(net,val,cfg,dev)
        row=dict(step=step,tokens=step*cfg.batch*cfg.context*cfg.accumulate,
                 validation=value,train=train_loss,lr=lr)
        history.append(row)
        print(row,flush=True)
        save()
    if not history: report()
    started=time.perf_counter()
    last,lr=None,None
    while step<end and (seconds is None or time.perf_counter()-started<seconds):
        last,lr,_=update(net,opt,data,cfg,rng,step,dev,schedule,accumulation)
        step+=1
        if step%interval==0: report(last,lr)
    if history[-1]['step']!=step: report(last,lr)
    return net.eval(),history


if __name__=='__main__':
    result=benchmark(dev=DEVICE)
    print('Benchmark',result,flush=True)
    RUN.mkdir(exist_ok=True)
    (RUN/'benchmark.json').write_text(json.dumps(result,indent=2))
    train(dev=DEVICE)
