"""Export measured training history and actual model samples to index.HTML."""
import json
from story_train import DATA,RUN,ROOT
from story_data import verify
from story_generate import load,generate,overlap
import torch

PROMPTS=['Once upon a time, a little rabbit wanted to visit the moon.',
         'One day, Emma found a small box in the garden.',
         'The dog was sad because he lost his favourite toy.']


def export(folder=DATA,run=RUN):
    torch.set_num_threads(2)
    net,tok=load(folder,run)
    examples=[]
    for prompt in PROMPTS:
        text=generate(net,tok,prompt)
        examples.append(dict(prompt=prompt,continuation=text,overlap=overlap(text,folder)))
    result=dict(data=verify(folder),benchmark=json.loads((run/'benchmark.json').read_text()),
                history=json.loads((run/'metrics.json').read_text()),examples=examples)
    (ROOT/'story_results.js').write_text('const storyResults = '+json.dumps(result,ensure_ascii=False)+';\n')
    return result


if __name__=='__main__': print(json.dumps(export()['examples'],indent=2))
