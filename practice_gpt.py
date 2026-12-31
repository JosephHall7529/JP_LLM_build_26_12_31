"""Replace the real decoder's attention kernel and train with your own gradients."""
import numpy as np
import gpt


def attention(q,k,v):
    # All inputs have shape (batch, heads, time, head_width).
    # Process all heads at once. Transpose only the final two axes of K.
    # Return (weighted values, probabilities). Probabilities must have
    # shape (batch, heads, time, time). Use gpt.softmax along the last axis.
    # A query may see its own key. Future keys must receive exactly zero.
    raise NotImplementedError('Implement batched causal attention')


def backward(dvalues,q,k,v,w):
    # Return dq, dk, dv. The upstream gradient dvalues has the shape of V.
    # Begin with Y = W V. Which two matrix products give dW and dV?
    # For each probability row w, apply diag(w) - w w^T to its incoming
    # gradient without allocating a Jacobian. Then differentiate Q K^T
    # and account for the scale. Avoid changing the cached inputs.
    raise NotImplementedError('Implement the attention backward pass')


def check(head,back):
    p = gpt.initial()
    batch = gpt.TRAIN[:8]
    expected,cache = gpt.forward(p,batch[:,:-1])
    actual,student = gpt.forward(p,batch[:,:-1],head)
    np.testing.assert_allclose(student[5],cache[5],atol=1e-10)
    np.testing.assert_allclose(actual,expected,atol=1e-10)
    print('Forward pass matches. Now propagate the gradient.')
    _,ref = gpt.objective(p,batch)
    _,grad = gpt.objective(p,batch,head,back)
    for name in ref:
        np.testing.assert_allclose(grad[name],ref[name],atol=1e-9,err_msg=name)
    print('All parameter gradients match. Training your decoder.')
    gpt.fit(p,head=head,back=back,verbose=True)
    return gpt.accuracy(p,gpt.TEST,head)


if __name__ == '__main__':
    print('Your held-out exact match',check(attention,backward))
