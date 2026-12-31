"""Lab 11. Compare learned absolute embeddings and rotary attention on identical BPE windows."""
import json
import torch
from bpe import BytePairs
from compare_tokens import ROOT, MERGES
from text_gpt import CONFIG, Decoder, corpus, device, optimise, rotate

SEEDS = (7, 17)
STEPS = 600


def matched(size,seed,rotation=rotate):
    torch.manual_seed(seed)
    absolute = Decoder(size,**CONFIG)
    rotary = Decoder(size,**CONFIG,position_mode='rope',rotation=rotation)
    # Copy every shared tensor. Omitting the position table would otherwise
    # shift the random draws used to initialise every later layer.
    rotary.load_state_dict({k:v for k,v in absolute.state_dict().items() if k!='position.weight'})
    return {'absolute':absolute,'rope':rotary}


def compare(rotation=rotate,steps=STEPS,seeds=SEEDS,folder=ROOT):
    dev = device()
    if dev=='cpu':
        torch.set_num_threads(2)
    train,valid = corpus()
    codec = BytePairs.fit(train,MERGES)
    x = torch.tensor(codec.encode(train),device=dev)
    y = torch.tensor(codec.encode(valid[:1])+codec.encode(valid[1:]),device=dev)
    results = []
    for seed in seeds:
        for mode,net in matched(len(codec.pieces),seed,rotation).items():
            print(seed,mode,flush=True)
            net.to(dev)
            torch.manual_seed(seed+1000)  # paired dropout, independent of initialisation
            history = optimise(net,x,y,steps)
            results.append(dict(seed=seed,mode=mode,history=history,
                                parameters=sum(p.numel() for p in net.parameters())))
            torch.save(dict(weights=net.state_dict(),config=dict(CONFIG,position_mode=mode),
                            kind='bpe',rules=codec.rules,alphabet='',seed=seed,history=history),
                       folder/f'lab11_{mode}_{seed}.pt')
    (folder/'position_runs.js').write_text('const positionRuns = '+json.dumps(results)+';\n',encoding='utf8')
    return results


if __name__ == '__main__':
    compare()
