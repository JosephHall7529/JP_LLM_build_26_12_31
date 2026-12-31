"""Run after text_gpt.py. Edit these settings directly in VSCodium."""
import torch
from text_gpt import load

PROMPT = 'alice was '
TEMPERATURE, TOP_K, TOP_P = .85, 0, .95
COUNT, SEED = 300, 11


def distribution(logits,temperature,top_k,top_p):
    """Filter one vector. Apply top-p to the renormalised top-k distribution."""
    if temperature <= 0 or not 0 < top_p <= 1 or top_k < 0:
        raise ValueError('Require positive temperature, nonnegative k and 0 < p <= 1')
    scores,order = logits.sort(descending=True,stable=True)
    scores = (scores-scores[0])/temperature
    if top_k:
        scores[top_k:] = -torch.inf
    if top_p < 1:
        mass = scores.softmax(0).cumsum(0)
        scores[1:] = scores[1:].masked_fill(mass[:-1]>=top_p,-torch.inf)
    return torch.zeros_like(scores).scatter(0,order,scores.softmax(0))


@torch.no_grad()
def generate(net,vocab,prompt=PROMPT,count=COUNT,seed=SEED,temperature=TEMPERATURE,
             top_k=TOP_K,top_p=TOP_P,policy=distribution):
    net.eval()
    text = prompt.lower()
    if not text or any(c not in vocab[1:] for c in text):
        raise ValueError('Use a nonempty prompt containing only known characters')
    ids = [vocab.index(c) for c in text]
    rng = torch.Generator().manual_seed(seed)
    dev = next(net.parameters()).device
    for _ in range(count):
        window = torch.tensor([ids[-net.context:]],device=dev)
        z = net(window)[0,-1].cpu()
        z[0] = -torch.inf  # Never emit the unknown symbol.
        probs = policy(z,temperature,top_k,top_p)
        ids.append(torch.multinomial(probs,1,generator=rng).item())
    return ''.join(vocab[i] for i in ids)


if __name__ == '__main__':
    torch.set_num_threads(1)
    print(generate(*load()))
