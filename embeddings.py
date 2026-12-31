"""Lab 02. Can shared word vectors predict an unseen pair? Run in VSCodium."""
from math import log
from random import Random

from train import softmax

TRAIN = [
    ('coffee', 'is', 'cold'), ('plasma', 'is', 'hot'),
    ('tea', 'is', 'cold'), ('tea', 'seems', 'cold'),
    ('steam', 'is', 'hot'), ('steam', 'seems', 'hot'),
]
TEST = [('coffee', 'seems', 'cold'), ('plasma', 'seems', 'hot')]
VOCAB = sorted({word for triple in TRAIN for word in triple})
D = 2


def initial(seed=7):
    # Each key names a row. Keeping the two tables separate lets the
    # same word play different roles as an input and a possible answer.
    rng = Random(seed)
    return {(table, word): [rng.uniform(-0.2, 0.2) for _ in range(width)]
            for table, width in [('E', D), ('W', 2*D)] for word in VOCAB}


def context(params, a, b):
    # Concatenation gives the subject and verb distinct coordinates.
    return params['E', a] + params['E', b]


def predict(params, a, b):
    h = context(params, a, b)
    scores = [sum(w*x for w,x in zip(params['W', word], h)) for word in VOCAB]
    return dict(zip(VOCAB, softmax(scores)))


def gradient(params, triple):
    """Backpropagate one target's loss through W and both lookups."""
    a,b,y = triple
    h = context(params, a, b)
    p = predict(params, a, b)
    grad = {key: [0.0]*len(row) for key,row in params.items()}
    for word in VOCAB:
        dz = p[word] - (word == y)
        grad['W', word] = [dz*x for x in h]
        # Each candidate contributes to both input vectors via W transpose.
        for j,w in enumerate(params['W', word]):
            token = a if j < D else b
            grad['E', token][j % D] += dz*w
    return grad


def update(params, examples, rate):
    # All examples see the same parameters before the full-batch update.
    batch = [gradient(params, triple) for triple in examples]
    for key,row in params.items():
        for j in range(len(row)):
            row[j] -= rate * sum(g[key][j] for g in batch) / len(batch)
    return params


def train(steps=120, rate=0.5, seed=7):
    params = initial(seed)
    for _ in range(steps):
        update(params, TRAIN, rate)
    return params


def loss(params, examples):
    return -sum(log(predict(params,a,b)[y]) for a,b,y in examples)/len(examples)


def count_probability(a,b,y):
    # Lab 01 smoothing on the same training split and vocabulary as Lab 02.
    matches = [z for i,j,z in TRAIN if (i,j) == (a,b)]
    return (matches.count(y)+0.1)/(len(matches)+0.1*len(VOCAB))


if __name__ == '__main__':
    print('Seed 7, learning rate 0.5, mean loss in nats per final word')
    print('Step   Train   Held out')
    for step in (0, 10, 30, 60, 120):
        model = train(step)
        print(f'{step:4}   {loss(model,TRAIN):.3f}   {loss(model,TEST):.3f}')
    for a,b,y in TEST:
        print(f'{a} {b} {y} | count {count_probability(a,b,y):.2%} '
              f'| learned {predict(model,a,b)[y]:.2%}')
