"""Run gpt.py first. Edit PROMPT in VSCodium to query the saved model."""
import gpt

PROMPT = 'dac|'

if __name__ == '__main__':
    if not gpt.CHECKPOINT.exists():
        raise SystemExit('Run gpt.py once to create reverse_gpt.npz.')
    print(gpt.complete(gpt.load(),PROMPT))
