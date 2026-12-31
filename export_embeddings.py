"""Run after changing training settings to refresh the offline browser data."""
import json
from pathlib import Path
import embeddings as e


def export():
    frames = []
    for step in (0, 5, 10, 15, 20, 25, 30, 60, 120):
        params = e.train(step)
        frames.append(dict(step=step, E={w:params['E',w] for w in e.VOCAB},
                           W={w:params['W',w] for w in e.VOCAB}))
    data = dict(train=e.TRAIN, test=e.TEST, frames=frames)
    return 'const lab02 = ' + json.dumps(data, separators=(',',':')) + ';\n'


if __name__ == '__main__':
    Path(__file__).with_name('frames.js').write_text(export(), encoding='utf8')
