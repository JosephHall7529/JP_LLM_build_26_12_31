"""Lab 13: bounded, reproducible TinyStories preparation. Run in VSCodium."""
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'story_data'
REVISION = 'f54c09fd23315a6f9c86f9dc80f725de7d8f9c64'
BASE = f'https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REVISION}/'
EOS = '<|endoftext|>'
VOCAB = 4096
TRAIN_BYTES = 8 * 1024**2
VALID_BYTES = 512 * 1024


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_prefix(split, limit):
    name = f'TinyStories-{split}.txt'
    req = Request(BASE+name, headers={'Range': f'bytes=0-{limit-1}'})
    with urlopen(req, timeout=90) as response:
        raw = response.read(limit)
    # Discard the final incomplete story and UTF-8 suffix.
    end = raw.rfind(EOS.encode())
    if end < 0:
        raise ValueError(f'No complete stories in {split}')
    return raw[:end].decode('utf-8'), hashlib.sha256(raw).hexdigest()


def documents(text):
    return list(dict.fromkeys(s.strip() for s in text.split(EOS) if s.strip()))


def build(train, valid, folder, vocab=VOCAB, source=None):
    if vocab < 257:
        raise ValueError('Need 256 bytes plus EOS')
    folder.mkdir(parents=True, exist_ok=True)
    train = list(dict.fromkeys(train))
    seen = set(train)
    valid = [s for s in dict.fromkeys(valid) if s not in seen]
    if not train or not valid:
        raise ValueError('Need nonempty disjoint train and validation')
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(train, trainers.BpeTrainer(vocab_size=vocab,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=[EOS], show_progress=False))
    tok.save(str(folder/'tokenizer.json'))
    eos = tok.token_to_id(EOS)
    files = ['tokenizer.json']
    info = dict(revision=REVISION,source=source, vocab=tok.get_vocab_size(),eos=eos,splits={})
    for name,rows in [('train',train),('valid',valid)]:
        path = folder/f'{name}.npy'
        # Consecutive stories are separated by an explicit EOS. Windows may cross EOS.
        ids = []
        for start in range(0,len(rows),512):
            for enc in tok.encode_batch(rows[start:start+512]):
                ids.extend(enc.ids)
                ids.append(eos)
        np.save(path,np.asarray(ids,dtype=np.uint16))
        files.append(path.name)
        info['splits'][name] = dict(stories=len(rows),tokens=len(ids))
    info['sha256'] = {name:digest(folder/name) for name in files}
    (folder/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    return info


def prepare(folder=DATA):
    train,a = fetch_prefix('train',TRAIN_BYTES)
    valid,b = fetch_prefix('valid',VALID_BYTES)
    return build(documents(train),documents(valid),folder,
                 source=dict(train_bytes=TRAIN_BYTES,valid_bytes=VALID_BYTES,
                             train_prefix_sha256=a,valid_prefix_sha256=b))


def verify(folder):
    info=json.loads((folder/'manifest.json').read_text())
    for name,expected in info['sha256'].items():
        if digest(folder/name)!=expected:
            raise ValueError('Data mismatch: '+name)
    return info


if __name__ == '__main__':
    print(json.dumps(prepare(),indent=2))
