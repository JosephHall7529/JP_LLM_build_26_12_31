"""Implement the sampling policy used by the actual decoder."""
import torch
from generate_text import generate
from text_gpt import load


def policy(logits,temperature,top_k,top_p):
    # Return probabilities in vocabulary order. This 1-D vector can contain
    # -inf for blocked tokens. Keep the input unchanged. Assume valid settings.
    #
    # Rescale by temperature. Keep the highest k scores (0 disables this
    # filter). Break ties by original token order. Normalise over survivors.
    # Now retain the smallest descending prefix reaching mass p, including
    # the token crossing the threshold. Renormalise and undo the permutation.
    #
    # Predict what happens to the size of that prefix as temperature rises.
    # Why might a fixed k admit unlikely letters after a very predictable prefix?
    raise NotImplementedError('Implement temperature, top-k and nucleus sampling')


def check(fn):
    z = torch.tensor([.1,.6,.3,0.]).log()
    original = z.clone()
    torch.testing.assert_close(fn(z,1.,0,.8),torch.tensor([0.,2/3,1/3,0.]))
    torch.testing.assert_close(fn(z,1.,2,.65),torch.tensor([0.,1.,0.,0.]))
    torch.testing.assert_close(fn(z,2.,0,1.),(z/2).softmax(0))
    torch.testing.assert_close(fn(torch.zeros(3),1.,1,1.),torch.tensor([1.,0.,0.]))
    torch.testing.assert_close(z,original)


if __name__ == '__main__':
    torch.set_num_threads(1)
    check(policy)
    model,vocab = load()
    for t in (.5,1.,1.4):
        print(t,generate(model,vocab,temperature=t,policy=policy))
