"""Deterministic byte-pair encoding over a continuous UTF-8 stream."""
from collections import Counter


def merge(ids,pair,new):
    result = []
    i = 0
    while i < len(ids):
        if i+1 < len(ids) and (ids[i],ids[i+1]) == pair:
            result.append(new)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return result


def learn(ids,budget):
    rules = []
    for rank in range(budget):
        counts = Counter(zip(ids,ids[1:]))
        if not counts or max(counts.values()) < 2:
            break
        # Maximise frequency, then choose the smallest pair of IDs.
        pair = min(counts,key=lambda p:(-counts[p],p))
        rules.append(pair)
        ids = merge(ids,pair,256+rank)
    return rules


class BytePairs:
    def __init__(self,rules):
        self.rules = [tuple(p) for p in rules]
        self.pieces = [bytes([i]) for i in range(256)]
        for a,b in self.rules:
            self.pieces.append(self.pieces[a]+self.pieces[b])

    @classmethod
    def fit(cls,text,budget=128,learner=learn):
        return cls(learner(list(text.encode('utf8')),budget))

    def encode(self,text):
        ids = list(text.encode('utf8'))
        for rank,pair in enumerate(self.rules):
            ids = merge(ids,pair,256+rank)
        return ids

    def decode(self,ids,errors='strict'):
        return b''.join(self.pieces[i] for i in ids).decode('utf8',errors)
