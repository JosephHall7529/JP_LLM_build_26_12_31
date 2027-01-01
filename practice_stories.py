"""Lab 14: implement two training mechanisms and run a separate experiment."""
import math
import torch


def schedule(step,cfg):
    # Derive the learning rate at each *optimizer* step. The first update
    # uses peak_lr/warmup; the warmup-th update uses peak_lr. After that,
    # use a half cosine to approach min_lr exactly at total_steps-1.
    # This function must depend on absolute step, not the current session.
    # Otherwise resuming a checkpoint restarts the warmup each day.
    raise NotImplementedError('Implement warmup and cosine decay')


def accumulated_loss(net,batches):
    # Each batch contains an equal number of tokens. Return the mean loss
    # as a scalar number, accumulating gradients on the model parameters.
    # Caller has zeroed gradients. Backpropagate separately per batch,
    # scaling each loss by the number of microbatches. This keeps only
    # one forward graph resident at a time. Do not call optimizer.step().
    # For the same total batch, compare with a single forward/backward.
    raise NotImplementedError('Implement gradient accumulation')


def check_schedule(fn):
    from story_train import Config
    cfg=Config()
    assert math.isclose(fn(0,cfg),cfg.peak_lr/cfg.warmup)
    assert math.isclose(fn(cfg.warmup-1,cfg),cfg.peak_lr)
    assert math.isclose(fn(cfg.total_steps-1,cfg),cfg.min_lr)
    assert fn(2000,cfg)>fn(3000,cfg)>cfg.min_lr


def check_accumulation(fn):
    from story_train import Config,model
    from torch.nn import functional as F
    from copy import deepcopy
    torch.manual_seed(7)
    a=model(32,Config(width=16,heads=2,layers=1,context=8))
    b=deepcopy(a)
    x=torch.randint(0,32,(4,8))
    y=torch.randint(0,32,(4,8))
    loss=F.cross_entropy(a(x).flatten(0,1),y.flatten())
    loss.backward()
    actual=fn(b,list(zip(x.chunk(2),y.chunk(2))))
    assert math.isclose(actual,loss.item(),abs_tol=1e-6)
    for p,q in zip(a.parameters(),b.parameters()):
        torch.testing.assert_close(p.grad,q.grad,atol=2e-6,rtol=1e-4)


if __name__=='__main__':
    check_schedule(schedule)
    check_accumulation(accumulated_loss)
    from story_train import train,ROOT
    # Both student functions drive the same 5.8M model. The reference
    # checkpoint stays intact.
    train(run=ROOT/'practice_runs'/'stories',schedule=schedule,
          accumulation=accumulated_loss,seconds=60)
