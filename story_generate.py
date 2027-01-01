"""Generate from the saved training checkpoint. Edit PROMPT in VSCodium."""
import torch
from tokenizers import Tokenizer
from story_train import DATA,RUN,Config,model
from story_data import digest,verify,EOS
from generate_text import distribution

PROMPT = 'Once upon a time, a little rabbit wanted to visit the moon.'
MAX_NEW = 120


@torch.no_grad()
def generate(net,tok,prompt=PROMPT,count=MAX_NEW,seed=11):
    net.eval()
    ids=tok.encode(prompt).ids
    if not ids: raise ValueError('Enter a nonempty prompt')
    eos=tok.token_to_id(EOS)
    rng=torch.Generator().manual_seed(seed)
    dev=next(net.parameters()).device
    new=[]
    for _ in range(count):
        z=net(torch.tensor([ids[-net.context:]],device=dev))[0,-1].cpu()
        p=distribution(z,.85,0,.95)
        idx=torch.multinomial(p,1,generator=rng).item()
        if idx==eos: break
        ids.append(idx)
        new.append(idx)
    return tok.decode(new,skip_special_tokens=True)


def load(folder=DATA,run=RUN):
    info=verify(folder)
    ck=torch.load(run/'checkpoint.pt',map_location='cpu',weights_only=True)
    if ck['data_sha256']!=digest(folder/'manifest.json'):
        raise ValueError('Checkpoint tokenizer/data mismatch')
    net=model(info['vocab'],Config(**ck['config']))
    net.load_state_dict(ck['weights'])
    return net.eval(),Tokenizer.from_file(str(folder/'tokenizer.json'))


def overlap(continuation,folder=DATA,n=5):
    """Fraction of whitespace word n-gram types absent from this training sample."""
    import numpy as np
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    eos=tok.token_to_id(EOS)
    ids=np.load(folder/'train.npy')
    def grams(text):
        words=text.lower().split()
        return set(zip(*(words[i:] for i in range(n))))
    candidate=grams(continuation)
    present=set()
    # Do not count n-grams spanning a story boundary.
    start=0
    for end in np.flatnonzero(ids==eos):
        present.update(candidate & grams(tok.decode(ids[start:end].tolist())))
        start=end+1
    return dict(n=n,distinct=len(candidate),novel=len(candidate-present))


if __name__=='__main__':
    torch.set_num_threads(2)
    net,tok=load()
    text=generate(net,tok)
    print(PROMPT+text)
    print(overlap(text))
