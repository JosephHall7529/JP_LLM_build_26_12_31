import unittest
try:
    import torch
    import tokenizers
except ImportError:
    torch=None


@unittest.skipUnless(torch,'Use uv sync --locked --extra text --extra stories')
class StoryTests(unittest.TestCase):
    def test_data_and_resume(self):
        import json
        import tempfile
        from pathlib import Path
        from story_data import build,verify
        from story_train import train,Config
        from story_generate import load,generate
        cfg=Config(width=16,heads=2,layers=1,context=8,batch=2,accumulate=2,
                   warmup=2,total_steps=4,eval_batches=1,dropout=.1)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); folder=root/'data'
            info=build(['A blue rabbit went home. '*4,'A red bird flew. '*5],
                       ['A blue rabbit went home. '*4,'Another story. '*10],folder,vocab=300)
            self.assertEqual(info['splits']['valid']['stories'],1)
            verify(folder)
            a,_=train(folder,root/'a',cfg,seconds=None,stop_step=4,dev='cpu',interval=1)
            train(folder,root/'b',cfg,seconds=None,stop_step=2,dev='cpu',interval=1)
            b,_=train(folder,root/'b',cfg,seconds=None,stop_step=4,dev='cpu',interval=1)
            for x,y in zip(a.parameters(),b.parameters()):
                torch.testing.assert_close(x,y,atol=0,rtol=0)
            loaded,tok=load(folder,root/'b')
            self.assertEqual(tok.decode(tok.encode('A blue rabbit.').ids),'A blue rabbit.')
            self.assertIsInstance(generate(loaded,tok,'A bird',count=2),str)
            self.assertIs(loaded.token.weight,loaded.readout[-1].weight)

    def test_reference_schedule(self):
        from practice_stories import check_schedule,check_accumulation
        from story_train import rate,accumulated_loss
        check_schedule(rate)
        check_accumulation(accumulated_loss)

    def test_causality(self):
        from story_train import model,Config
        m=model(300,Config(width=16,heads=2,layers=1,context=8)).eval()
        x=torch.randint(0,300,(2,8))
        torch.testing.assert_close(m(x)[:,:4],m(x[:,:4]))

    def test_default_size(self):
        from story_train import Config,model
        m=model(4096,Config())
        self.assertEqual(sum(p.numel() for p in m.parameters()),5795332)


if __name__=='__main__': unittest.main()
