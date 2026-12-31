"""Generate offline samples and next-character distributions from local weights."""
import json
from pathlib import Path
import torch
from generate_text import generate
from text_gpt import SAVE, load


@torch.no_grad()
def export():
    torch.set_num_threads(1)
    net,vocab = load()
    history = torch.load(SAVE,weights_only=True,map_location='cpu')['history']
    examples = []
    for prompt in ('alice was ', 'the rabbit ', 'she said '):
        ids = torch.tensor([[vocab.index(c) for c in prompt]])
        logits = net(ids)[0,-1,1:].tolist()
        samples = []
        for label,t,k,p in [('Greedy',1,1,1),('Cool',.5,0,1),('Base',1,0,1),
                            ('Warm',1.35,0,1),('Top 5',1,5,1),('Nucleus',1,0,.9)]:
            text = generate(net,vocab,prompt,count=140,temperature=t,top_k=k,top_p=p)
            samples.append(dict(label=label,t=t,k=k,p=p,text=text))
        examples.append(dict(prompt=prompt,logits=logits,samples=samples))
    data = dict(history=history,vocab=vocab[1:],examples=examples)
    Path(__file__).with_name('prose.js').write_text(
        'const prose = '+json.dumps(data,ensure_ascii=False)+';\n',encoding='utf8')


if __name__ == '__main__':
    export()
