"""Learn a vocabulary, then plug your algorithm into the paired GPT run."""
from collections import Counter
from bpe import BytePairs, merge


def learn(ids,budget):
    # Return an ordered list of pairs of integer token IDs. Initially each
    # ID denotes one UTF-8 byte. New IDs start at 256 and follow rule order.
    # Choose the most frequent adjacent pair, breaking ties by the smallest
    # tuple. Stop if no pair occurs twice or the budget is exhausted.
    #
    # Count overlapping observations, then call merge(ids,pair,new_id) to
    # replace non-overlapping occurrences. Why must the frequencies change
    # before the next choice? Trace "aaaaa" and "abababab" by hand.
    # Never learn new pairs from the validation text or a user's prompt.
    raise NotImplementedError('Implement merge learning')


def check(learner):
    codec = BytePairs.fit('abababab',8,learner)
    assert codec.rules == [(97,98),(256,256)]
    assert codec.encode('abab') == [257]
    assert BytePairs.fit('aaaaa',1,learner).encode('aaaaa') == [256,256,97]
    assert BytePairs.fit('abbabba',1,learner).rules == [(97,98)]
    assert BytePairs.fit('abcd',8,learner).rules == []
    print('Merge checks passed.')


if __name__ == '__main__':
    check(learn)
    from compare_tokens import compare, ROOT
    folder = ROOT/'practice_runs'
    folder.mkdir(exist_ok=True)
    compare(learner=learn,folder=folder)
