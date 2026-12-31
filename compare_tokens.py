"""Lab 10. Run a paired comparison without overwriting the original GPT."""
from pathlib import Path
import math
import json
import torch
from bpe import BytePairs, learn
from text_gpt import CONFIG, Decoder, corpus, device, optimise, prepare

ROOT = Path(__file__).resolve().parent
STEPS = 1200
MERGES = 128


def compare(learner=learn,steps=STEPS,folder=ROOT):
    dev = device()
    if dev == 'cpu':
        torch.set_num_threads(2)
    train,valid = corpus()
    alphabet,x,y = prepare(train,valid)
    if 0 in y:
        raise ValueError('The character baseline cannot represent every validation character')
    codec = BytePairs.fit(train,MERGES,learner)
    # Force the same one-character prefix in both streams. No BPE merge
    # crosses this boundary, so the scored suffix is byte-for-byte identical.
    prefix = codec.encode(valid[0])
    if len(prefix)!=1:
        raise ValueError('Use a single-byte validation prefix')
    byte_count = len(valid[1:].encode())
    runs = []
    for label,inputs,targets,size in [
        ('character',x,y,len(alphabet)),
        ('bpe',torch.tensor(codec.encode(train)),
         torch.tensor(prefix+codec.encode(valid[1:])),len(codec.pieces))]:
        print(label,flush=True)
        torch.manual_seed(7)
        net = Decoder(size,**CONFIG).to(dev)
        history = optimise(net,inputs.to(dev),targets.to(dev),steps)
        # Compare the code length of the canonical token sequences in bits.
        curve = [[step,nll*(len(targets)-1)/math.log(2)/byte_count] for step,nll in history]
        runs.append(dict(name=label,vocabulary=size,tokens=len(inputs),
                         parameters=sum(p.numel() for p in net.parameters()),
                         targets=len(targets)-1,curve=curve))
        print('bits per byte',curve[-1][1],flush=True)
        torch.save(dict(weights=net.state_dict(),config=CONFIG,kind=label,
                        rules=codec.rules if label=='bpe' else [],
                        alphabet=alphabet if label=='character' else '',
                        history=history),folder/f'lab10_{label}.pt')
    result = dict(rules=codec.rules,runs=runs,bytes=byte_count,train_bytes=len(train.encode()))
    (folder/'token_runs.js').write_text('const tokenRuns = '+json.dumps(result)+';\n',encoding='utf8')
    return result


if __name__ == '__main__':
    compare()
