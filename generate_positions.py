"""Generate from the two Lab 11 checkpoints using identical sampling settings."""
import torch
from generate_tokens import sample, ROOT

SEED = 7
PROMPT = 'alice was '

if __name__ == '__main__':
    torch.set_num_threads(1)
    for mode in ('absolute','rope'):
        print(mode,sample(ROOT/f'lab11_{mode}_{SEED}.pt',prompt=PROMPT))
