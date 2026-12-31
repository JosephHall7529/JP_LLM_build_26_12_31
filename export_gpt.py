"""Export actual greedy decoding traces from the local checkpoint."""
import json
from pathlib import Path
import numpy as np
import gpt


def traces(p):
    ids = gpt.TEST[:,:4]
    records = [{'prompt': ''.join(gpt.TOKENS[i] for i in row), 'steps': []}
               for row in ids]
    for _ in range(3):
        logits,cache = gpt.forward(p,ids)
        probs = gpt.softmax(logits[:,-1])
        for record,w,prob in zip(records,cache[5],probs):
            record['steps'].append(dict(weights=w[:,-1].round(6).tolist(),
                                        token=gpt.TOKENS[prob.argmax()],
                                        probability=round(float(prob.max()),6)))
        ids = np.column_stack((ids,probs.argmax(-1)))
    return records


if __name__ == '__main__':
    p = gpt.load()
    data = [traces(p)]
    p['position'].fill(0)
    data.append(traces(p))
    Path(__file__).with_name('decoder.js').write_text(
        'const decoderRuns = '+json.dumps(data,separators=(',',':'))+';\n',encoding='utf8')
