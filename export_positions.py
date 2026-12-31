"""Extract pre-rotation vectors and verify the diagram against PyTorch attention."""
import json
import torch
from bpe import BytePairs
from compare_positions import ROOT
from text_gpt import Decoder, rotate


@torch.no_grad()
def probe(net,ids):
    x = net.token(torch.tensor([ids]))
    layer = net.blocks[0]
    q,k,v = layer.qkv(layer.ln1(x)).reshape(1,len(ids),3,layer.heads,-1).permute(2,0,3,1,4)
    q1,k1 = rotate(q),rotate(k)
    scores = (q1 @ k1.transpose(-1,-2))/q.size(-1)**.5
    future = torch.ones_like(scores,dtype=torch.bool).triu(1)
    weights = scores.masked_fill(future,-torch.inf).softmax(-1)
    actual = torch.nn.functional.scaled_dot_product_attention(q1,k1,v,is_causal=True)
    error = (weights@v-actual).abs().max().item()
    torch.testing.assert_close(weights@v,actual,atol=1e-5,rtol=1e-5)
    return dict(q=q[0,0].tolist(),k=k[0,0].tolist(),error=error)


def export(path=ROOT/'lab11_rope_7.pt'):
    ck = torch.load(path,weights_only=True,map_location='cpu')
    net = Decoder(256+len(ck['rules']),**ck['config'])
    net.load_state_dict(ck['weights'])
    codec = BytePairs(ck['rules'])
    ids = codec.encode('alice was beginning to get very tired of sitting by her sister on the bank')
    data = probe(net.eval(),ids)
    data['tokens'] = [codec.decode([idx]).replace(' ','␣') for idx in ids]
    data['seed'] = ck['seed']
    (ROOT/'position_probe.js').write_text('const positionProbe = '+json.dumps(data)+';\n',encoding='utf8')
    return data


if __name__ == '__main__':
    export()
