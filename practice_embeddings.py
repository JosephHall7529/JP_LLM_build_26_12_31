"""Implement a full training update. Run this file to check your work."""
from math import isclose, log
from embeddings import initial, TRAIN, TEST, VOCAB, loss, predict


def update(params, examples, rate):
    # Train both tables on the mean negative log-likelihood of a batch.
    # Return the updated parameter dictionary. You may modify it in place.
    #
    # params['E', word] is a D-vector. params['W', word] is a 2D-vector.
    # For each (a,b,y), concatenate the embeddings to form h, then use
    # predict(params,a,b) for the probability dictionary. Lab 01 gives
    # the logit gradient. Derive the outer product for W and propagate
    # through W transpose to find the two embedding gradients.
    #
    # A word can occur several times. Accumulate all contributions before
    # changing any parameter. What goes wrong if W changes halfway through?
    # Try freezing E afterwards. Compare held-out loss at the same step.
    pass


def check():
    # A numerical derivative checks your whole batch without using the
    # reference implementation of backpropagation.
    base = initial()
    rate = 0.5
    model = update(initial(), TRAIN, rate)
    assert model is not None, 'Implement update() first'
    for key,row in base.items():
        for i,x in enumerate(row):
            h = 1e-5
            row[i] = x+h
            plus = loss(base, TRAIN)
            row[i] = x-h
            minus = loss(base, TRAIN)
            row[i] = x
            expected = (plus-minus)/(2*h)
            actual = (x-model[key][i])/rate
            assert isclose(actual, expected, abs_tol=1e-7), (key,i,actual,expected)
    for _ in range(119):
        model = update(model, TRAIN, rate)
    print('Held-out loss', loss(model, TEST), 'uniform baseline', log(len(VOCAB)))
    for a,b,y in TEST:
        p = predict(model,a,b)
        assert max(p,key=p.get) == y, (a,b,p)
    print('Batch gradient and held-out predictions passed.')


if __name__ == '__main__':
    check()
