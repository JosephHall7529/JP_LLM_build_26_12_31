import unittest
from math import log
import embeddings as e


class EmbeddingTests(unittest.TestCase):
    def test_split(self):
        for a,b,y in e.TEST:
            self.assertNotIn((a,b), {(i,j) for i,j,_ in e.TRAIN})
            self.assertTrue({a,b,y} <= set(e.VOCAB))
            self.assertAlmostEqual(e.count_probability(a,b,y), 1/len(e.VOCAB))

    def test_gradient(self):
        params = e.initial()
        pair = ('coffee','is','cold')
        grad = e.gradient(params, pair)
        for key,row in params.items():
            for i,x in enumerate(row):
                h = 1e-5
                row[i] = x+h
                plus = e.loss(params,[pair])
                row[i] = x-h
                minus = e.loss(params,[pair])
                row[i] = x
                self.assertAlmostEqual(grad[key][i], (plus-minus)/(2*h), places=7)

    def test_training(self):
        params = e.train()
        self.assertEqual(params, e.train())
        self.assertLess(e.loss(params,e.TEST), log(len(e.VOCAB)))
        for a,b,y in e.TEST:
            p = e.predict(params,a,b)
            self.assertAlmostEqual(sum(p.values()),1)
            self.assertEqual(max(p,key=p.get),y)

    def test_exercise(self):
        import practice_embeddings as tasks
        from unittest.mock import patch
        with patch.object(tasks, 'update', e.update):
            tasks.check()


if __name__ == '__main__':
    unittest.main()
