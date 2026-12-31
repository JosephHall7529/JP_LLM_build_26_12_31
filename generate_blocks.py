"""Generate continuations from four trained Lab 12 checkpoints."""
import torch
from generate_tokens import ROOT,sample

SEED = 7
PROMPT = 'alice was '


def samples(folder=ROOT,seed=SEED,prompt=PROMPT):
    return {name: sample(folder/f'lab12_{name}_{seed}.pt',prompt=prompt)
            for name in ('layer_gelu','rms_gelu','layer_swiglu','rms_swiglu')}


if __name__ == '__main__':
    torch.set_num_threads(1)
    for name,text in samples().items():
        print(name,text)
