"""Export a real pre-FFN vector and three gate channels for the Lab 12 viewer."""
import json
import torch
from bpe import BytePairs
from text_gpt import ROOT,Decoder


@torch.no_grad()
def probe(path):
    ck = torch.load(path,weights_only=True,map_location='cpu')
    codec = BytePairs(ck['rules'])
    net = Decoder(len(codec.pieces),**ck['config'])
    net.load_state_dict(ck['weights'])
    net.eval()
    ff = net.blocks[0].ff
    captured = []
    def capture(module,args):
        captured.append(args[0][0,-1])
    hook = ff.register_forward_pre_hook(capture)
    prompt = 'alice was '
    net(torch.tensor([codec.encode(prompt)]))
    hook.remove()
    x = captured[0]
    a,b = ff[1].branches(ff[0](x)).chunk(2)
    product = ff[1].fn(a,b)
    # Choose examples by gate input, independently of the validation losses.
    selected = [a.argmin().item(),a.abs().argmin().item(),a.argmax().item()]
    channels = [dict(index=i,a=a[i].item(),b=b[i].item(),product=product[i].item())
                for i in selected]
    return dict(prompt=prompt,x=x.tolist(),channels=channels)


if __name__ == '__main__':
    data = probe(ROOT/'lab12_rms_swiglu_7.pt')
    (ROOT/'block_probe.js').write_text('const blockProbe = '+json.dumps(data)+';\n',encoding='utf8')
