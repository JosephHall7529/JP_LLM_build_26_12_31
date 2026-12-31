"""One attention head. Use the learned embeddings as a controlled probe."""
from math import sqrt
from embeddings import train
from train import softmax


def attend(q, k, v, causal=True):
    """For nonempty rectangular matrices with one row per token."""
    output, weights = [], []
    scale = sqrt(len(q[0]))
    for i,query in enumerate(q):
        # Exclude future keys from both the numerator and denominator.
        end = i+1 if causal else len(k)
        scores = [sum(a*b for a,b in zip(query,key))/scale for key in k[:end]]
        row = softmax(scores) + [0.0]*(len(k)-end)
        weights.append(row)
        output.append([sum(p*x for p,x in zip(row,column)) for column in zip(*v)])
    return output, weights


def probe(params, words, causal=True):
    # Identity projections deliberately isolate the attention operation.
    x = [params['E',word] for word in words]
    return attend(x,x,x,causal)


if __name__ == '__main__':
    params = train()
    for causal in (True,False):
        print('Causal mask', causal)
        for last in ('tea','steam'):
            words = ['coffee','is',last]
            out,w = probe(params,words,causal)
            print(words, 'output at is', out[1], 'weights', w[1])
