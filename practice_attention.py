"""Build a causal attention head and check that future information cannot leak."""
from math import sqrt, isclose
from train import softmax


def attend(q, k, v):
    # Inputs are lists of token rows. Q and K have shape T × d, V has
    # shape T × m. Return (output, weights) of shapes T × m and T × T.
    #
    # Implement softmax(Q K^T / sqrt(d) + mask) V from first principles.
    # Each query selects keys and retrieves a mixture of their values.
    # Position i may use positions 0 through i, including itself.
    # Think about when to apply the mask. A hidden key must have zero
    # influence on the normalisation as well as on the weighted sum.
    #
    # Experiment after passing. Remove the mask and change a future key
    # while keeping its value zero. Can earlier outputs still change?
    pass


def check():
    q = [[1.,1.], [1.,1.], [0.,0.]]
    k = [[0.,0.], [1.,1.], [1.,0.]]
    v = [[2.], [8.], [5.]]
    result = attend(q,k,v)
    assert result is not None, 'Implement attend() first'
    out,w = result
    assert len(out) == len(w) == 3 and all(len(r) == 1 for r in out)
    for i,row in enumerate(w):
        assert len(row) == 3 and isclose(sum(row),1)
        assert all(x == 0 for x in row[i+1:]), 'Future weight'
    assert isclose(w[1][1], softmax([0,sqrt(2)])[1]), 'Check scaling'
    assert isclose(out[1][0], 2*w[1][0]+8*w[1][1])
    assert isclose(out[2][0],5), 'A zero query averages the visible values'
    changed,weights = attend(q,k[:2]+[[999.,999.]],v[:2]+[[-99.]])
    assert changed[:2] == out[:2] and weights[:2] == w[:2], 'Future leakage'
    assert changed[2] != out[2], 'The final position can see the change'
    print('Scaling, masking and future perturbation passed.')


if __name__ == '__main__':
    check()
