"""Lab 12. A paired 2 x 2 experiment using the Lab 11 RoPE control."""
import json
import torch
from bpe import BytePairs
from block_ops import rms,gate
from compare_positions import matched,SEEDS,STEPS
from compare_tokens import ROOT,MERGES
from text_gpt import CONFIG,Decoder,corpus,device,optimise


def models(size,seed,rms_fn=rms,gate_fn=gate):
    common = matched(size,seed)['rope'].state_dict()
    for r,s in ((False,False),(True,False),(False,True),(True,True)):
        config = dict(CONFIG,position_mode='rope',rmsnorm=r,swiglu=s)
        # Re-seeding also matches both gated branches across the two norms.
        torch.manual_seed(seed+2000)
        model = Decoder(size,**config,rms_fn=rms_fn,gate_fn=gate_fn)
        weights = model.state_dict()
        for name in weights:
            if name in common:
                weights[name] = common[name]
        model.load_state_dict(weights)
        yield config,model


def effects(losses):
    """Order: Layer/GELU, RMS/GELU, Layer/SwiGLU, RMS/SwiGLU."""
    a,b,c,d = losses
    return dict(norm=((b-a)+(d-c))/2,ff=((c-a)+(d-b))/2,
                interaction=(d-c)-(b-a))


def compare(steps=STEPS,seeds=SEEDS,folder=ROOT,rms_fn=rms,gate_fn=gate):
    dev = device()
    if dev=='cpu':
        torch.set_num_threads(2)
    train,valid = corpus()
    codec = BytePairs.fit(train,MERGES)
    x = torch.tensor(codec.encode(train),device=dev)
    y = torch.tensor(codec.encode(valid[:1])+codec.encode(valid[1:]),device=dev)
    results = []
    for seed in seeds:
        cells = []
        for config,net in models(len(codec.pieces),seed,rms_fn,gate_fn):
            name = ('rms' if config['rmsnorm'] else 'layer')+'_'+('swiglu' if config['swiglu'] else 'gelu')
            print(seed,name,flush=True)
            net.to(dev)
            torch.manual_seed(seed+1000)
            history = optimise(net,x,y,steps)
            cells.append(dict(name=name,parameters=sum(p.numel() for p in net.parameters()),history=history))
            torch.save(dict(weights=net.state_dict(),config=config,kind='bpe',rules=codec.rules,
                            alphabet='',seed=seed,history=history),folder/f'lab12_{name}_{seed}.pt')
        delta = effects([cell['history'][-1][1] for cell in cells])
        results.append(dict(seed=seed,cells=cells,effects=delta))
        print(delta,flush=True)
    (folder/'block_runs.js').write_text('const blockRuns = '+json.dumps(results)+';\n',encoding='utf8')
    return results


if __name__ == '__main__':
    compare()
