import torch.nn as nn
import torch
import tiktoken
# CONFIG
GPT_CONFIG_124M={
    "vocab_size":50257,
    "context_length":1024,
    "emb_dim":768,
    "n_heads":12,
    "n_layers":12,
    "drop_rate":0.1,
    "qkv_bias":False
}

# DUMMY GPT MODEL 

class DummyGPTModel(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.tok_emb=nn.Embedding(config['vocab_size'],config['emb_dim'])
        # Embedding(50257, 768)
        self.pos_emb=nn.Embedding(config['context_length'],config['emb_dim'])
        # Embedding(1024, 768)
        self.drop_emb=nn.Dropout(config['drop_rate'])
        # Dropout(p=0.1, inplace=False)

        # Use placeholder for LayerNorm
        self.trf_blocks=nn.Sequential(*[DummyTransformerBlock(config) for _ in range(config['n_layers'])])
        # Sequential(
        # (0): DummyTransformerBlock()
        # (1): DummyTransformerBlock()
        # (2): DummyTransformerBlock()
        # (3): DummyTransformerBlock()
        # (4): DummyTransformerBlock()
        # (5): DummyTransformerBlock()
        # (6): DummyTransformerBlock()
        # (7): DummyTransformerBlock()
        # (8): DummyTransformerBlock()
        # (9): DummyTransformerBlock()
        # (10): DummyTransformerBlock()
        # (11): DummyTransformerBlock()
        # )
        # Use Placeholder for LayerNorm
        self.final_norm=DummyLayerNorm(config['emb_dim'])
        # DummyLayerNorm()
        self.out_head=nn.Linear(config['emb_dim'],config['vocab_size'],bias=False)
        # Linear(in_features=768, out_features=50257, bias=False)

    
    def forward(self,in_idx):
        batch_size,seq_len=in_idx.shape # 2 4
        tok_embeds=self.tok_emb(in_idx)
    #     tensor([[[-1.0569, -0.1620, -0.0625,  ..., -1.4939, -0.0279,  0.9712],
    #      [ 0.1932, -1.0728, -0.0268,  ...,  0.5108, -0.6378,  0.6182],
    #      [ 0.1068,  0.8738,  0.1756,  ..., -0.3512, -0.0654, -0.6449],
    #      [ 0.2908, -0.6149, -0.9172,  ..., -1.2525, -1.0069, -0.3231]],

    #     [[-1.0569, -0.1620, -0.0625,  ..., -1.4939, -0.0279,  0.9712],
    #      [ 0.1932, -1.0728, -0.0268,  ...,  0.5108, -0.6378,  0.6182],
    #      [ 0.1068,  0.8738,  0.1756,  ..., -0.3512, -0.0654, -0.6449],
    #      [ 0.2908, -0.6149, -0.9172,  ..., -1.2525, -1.0069, -0.3231]]],
    #    grad_fn=<EmbeddingBackward0>)
        pos_embeds=self.pos_emb(torch.arange(seq_len,device=in_idx.device))
    #    tensor([[ 1.2162, -1.2258, -0.4291,  ...,  0.6180, -1.1368, -2.6319],
    #     [-1.5087,  0.9291,  0.6993,  ..., -0.1642, -0.5121, -0.7825],
    #     [-0.3115, -0.9594,  0.5569,  ...,  1.7509,  1.3687, -1.2240],
    #     [ 0.5195,  1.4358, -0.7854,  ..., -1.2784,  0.0887, -1.0105]],
    #    grad_fn=<EmbeddingBackward0>)
        x=tok_embeds + pos_embeds
    #   tensor([[[ 0.1593, -1.3877, -0.4916,  ..., -0.8759, -1.1647, -1.6607],
    #      [-1.3155, -0.1437,  0.6725,  ...,  0.3466, -1.1499, -0.1643],
    #      [-0.2047, -0.0856,  0.7325,  ...,  1.3997,  1.3033, -1.8689],
    #      [ 0.8103,  0.8209, -1.7026,  ..., -2.5309, -0.9182, -1.3336]],

    #     [[ 0.1593, -1.3877, -0.4916,  ..., -0.8759, -1.1647, -1.6607],
    #      [-1.3155, -0.1437,  0.6725,  ...,  0.3466, -1.1499, -0.1643],
    #      [-0.2047, -0.0856,  0.7325,  ...,  1.3997,  1.3033, -1.8689],
    #      [ 0.8103,  0.8209, -1.7026,  ..., -2.5309, -0.9182, -1.3336]]],
    #    grad_fn=<AddBackward0>)
        x=self.drop_emb(x)
    #     tensor([[[ 0.1770, -1.5419, -0.5462,  ..., -0.9732, -0.0000, -1.8452],
    #      [-1.4617, -0.1597,  0.7473,  ...,  0.0000, -1.2776, -0.1826],
    #      [-0.2274, -0.0951,  0.8139,  ...,  1.5552,  1.4481, -2.0766],
    #      [ 0.9004,  0.9121, -1.8918,  ..., -2.8121, -1.0202, -1.4818]],

    #     [[ 0.1770, -1.5419, -0.5462,  ..., -0.9732, -1.2942, -1.8452],
    #      [-1.4617, -0.1597,  0.7473,  ...,  0.3852, -1.2776, -0.1826],
    #      [-0.2274, -0.0000,  0.8139,  ...,  1.5552,  1.4481, -2.0766],
    #      [ 0.9004,  0.9121, -1.8918,  ..., -2.8121, -1.0202, -1.4818]]],
    #    grad_fn=<MulBackward0>)
        x=self.trf_blocks(x)
    #     tensor([[[ 0.1770, -1.5419, -0.5462,  ..., -0.9732, -0.0000, -1.8452],
    #      [-1.4617, -0.1597,  0.7473,  ...,  0.0000, -1.2776, -0.1826],
    #      [-0.2274, -0.0951,  0.8139,  ...,  1.5552,  1.4481, -2.0766],
    #      [ 0.9004,  0.9121, -1.8918,  ..., -2.8121, -1.0202, -1.4818]],

    #     [[ 0.1770, -1.5419, -0.5462,  ..., -0.9732, -1.2942, -1.8452],
    #      [-1.4617, -0.1597,  0.7473,  ...,  0.3852, -1.2776, -0.1826],
    #      [-0.2274, -0.0000,  0.8139,  ...,  1.5552,  1.4481, -2.0766],
    #      [ 0.9004,  0.9121, -1.8918,  ..., -2.8121, -1.0202, -1.4818]]],
    #    grad_fn=<MulBackward0>)
        x=self.final_norm(x)
    #    tensor([[[ 0.1770, -1.5419, -0.5462,  ..., -0.9732, -0.0000, -1.8452],
    #      [-1.4617, -0.1597,  0.7473,  ...,  0.0000, -1.2776, -0.1826],
    #      [-0.2274, -0.0951,  0.8139,  ...,  1.5552,  1.4481, -2.0766],
    #      [ 0.9004,  0.9121, -1.8918,  ..., -2.8121, -1.0202, -1.4818]],

    #     [[ 0.1770, -1.5419, -0.5462,  ..., -0.9732, -1.2942, -1.8452],
    #      [-1.4617, -0.1597,  0.7473,  ...,  0.3852, -1.2776, -0.1826],
    #      [-0.2274, -0.0000,  0.8139,  ...,  1.5552,  1.4481, -2.0766],
    #      [ 0.9004,  0.9121, -1.8918,  ..., -2.8121, -1.0202, -1.4818]]],
    #    grad_fn=<MulBackward0>)
        logits=self.out_head(x)
    #     tensor([[[-0.0936, -0.3510, -0.8013,  ...,  0.9000,  0.1121, -0.2437],
    #      [ 1.0023, -0.7306,  0.2872,  ...,  0.6647, -1.7143,  0.9974],
    #      [ 0.7396,  1.2713, -0.5068,  ..., -0.7225, -0.9016,  0.0299],
    #      [-0.0826,  1.2321,  0.3650,  ...,  1.4246,  1.6754,  1.3167]],

    #     [[-0.7118,  0.2894, -0.7138,  ...,  1.2888, -0.3029,  0.1194],
    #      [ 1.2164, -0.5994,  0.3086,  ...,  0.3504, -1.3426,  0.5646],
    #      [ 0.5273,  1.5959, -0.8461,  ..., -0.3660, -1.1211,  0.2694],
    #      [-0.4555,  0.7618,  0.1236,  ...,  1.7468,  1.5606,  0.9365]]],
    #    grad_fn=<UnsafeViewBackward0>)
        return logits 

class DummyTransformerBlock(nn.Module):
    def __init__(self,config):
        super().__init__()

    def forward(self,x):
        return x

class DummyLayerNorm(nn.Module):
    def __init__(self,emb_dim,eps=1e-5):
         super().__init__()
         self.eps=eps
         self.scale=nn.Parameter(torch.ones(emb_dim))
         self.shift=nn.Parameter(torch.zeros(emb_dim))

    def forward(self,x):
        mean= x.mean(dim=-1,keepdim=True)
        var= x.var(dim=-1,keepdim=True,unbiased=False) # baseles correction 
        norm_x=(x-mean)/torch.sqrt(var+self.eps)

        return self.scale * norm_x + self.shift
    
class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self,x):
        # GELU x== 0.5*x*(1+tanh[sqrt(2/pi)])*(x+0.044715*x**3)]
        return 0.5 * x * (1+torch.tanh(torch.sqrt(torch.tensor(2.0/torch.pi)) * (x+0.044715*torch.pow(x,3))))
    
class FeedForward(nn.Module):
    def __init__(self,config):
       super().__init__()
       self.layers=nn.Sequential(
           nn.Linear(config['emb_dim'],4*config['emb_dim']),
           GELU(),
           nn.Linear(4*config['emb_dim'],config['emb_dim']),
       )

    def forward(self,x):  
        return self.layers(x)



tokenizer=tiktoken.get_encoding("gpt2")
batch=[]
txt="Every effort moves you"
text1="Every day holds a"
batch.append(torch.tensor(tokenizer.encode(txt)))
batch.append(torch.tensor(tokenizer.encode(txt)))
batch=torch.stack(batch,dim=0)

ffn=FeedForward(GPT_CONFIG_124M)
x=torch.rand(2,3,768)
out=ffn(x)

# tensor([[[-0.1889, -0.1106, -0.1829,  ..., -0.0051,  0.1110,  0.1235],
#          [-0.1314, -0.1914, -0.1700,  ..., -0.0540,  0.0619,  0.1209],
#          [-0.1487, -0.1289, -0.1401,  ...,  0.0479,  0.0929,  0.1099]],

#         [[-0.1516, -0.1058, -0.1405,  ...,  0.0634,  0.0991,  0.1095],
#          [-0.0767, -0.1067, -0.0754,  ...,  0.0233,  0.0924,  0.1684],
#          [-0.1277, -0.0915, -0.1214,  ...,  0.0626,  0.1138,  0.0369]]],
#        grad_fn=<ViewBackward0>)
