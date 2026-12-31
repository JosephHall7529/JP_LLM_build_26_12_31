"""Generate with either Lab 10 checkpoint. Run compare_tokens.py first."""
import codecs
import torch
from bpe import BytePairs
from compare_tokens import ROOT
from generate_text import distribution, generate
from text_gpt import Decoder

PROMPT = 'alice was '
COUNT = 100


def allowed(codec,pending,remaining):
    # A token may end partway through a character. Keep only legal UTF-8
    # continuations and reserve enough draws to finish the last character.
    decoder = codecs.getincrementaldecoder('utf8')()
    mask = []
    for piece in codec.pieces:
        decoder.reset()
        try:
            decoder.decode(pending+piece)
            tail = decoder.getstate()[0]
            need = (2 if tail[0]<224 else 3 if tail[0]<240 else 4)-len(tail) if tail else 0
            mask.append(need <= remaining)
        except UnicodeDecodeError:
            mask.append(False)
    return torch.tensor(mask)


@torch.no_grad()
def sample(path,prompt=PROMPT,count=COUNT,seed=11):
    ck = torch.load(path,weights_only=True,map_location='cpu')
    codec = BytePairs(ck['rules'])
    size = len(ck['alphabet']) or len(codec.pieces)
    net = Decoder(size,**ck['config'])
    net.load_state_dict(ck['weights'])
    net.eval()
    if ck['kind']=='character':
        return generate(net,ck['alphabet'],prompt,count,seed)
    if not prompt:
        raise ValueError('Provide a nonempty prompt')
    ids = codec.encode(prompt.lower())
    rng = torch.Generator().manual_seed(seed)
    decoder = codecs.getincrementaldecoder('utf8')()
    masks = {}
    for step in range(count):
        z = net(torch.tensor([ids[-net.context:]]))[0,-1]
        key = decoder.getstate()[0], min(3,count-step-1)
        if key not in masks:
            masks[key] = allowed(codec,*key)
        z[~masks[key]] = -torch.inf
        idx = torch.multinomial(distribution(z,.85,0,.95),1,generator=rng).item()
        decoder.decode(codec.pieces[idx])
        ids.append(idx)
    return codec.decode(ids)


if __name__ == '__main__':
    torch.set_num_threads(1)
    for name in ('character','bpe'):
        print(name,sample(ROOT/f'lab10_{name}.pt'))
