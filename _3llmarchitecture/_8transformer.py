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


# COMPONENTS OF TRANSFORMERS 
#  1.LAYER NORMALIZATION
class LayerNorm(nn.Module):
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

# 2. GELU
class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self,x):
        # GELU x== 0.5*x*(1+tanh[sqrt(2/pi)])*(x+0.044715*x**3)]
        return 0.5 * x * (1+torch.tanh(torch.sqrt(torch.tensor(2.0/torch.pi)) * (x+0.044715*torch.pow(x,3))))
    
# 3. FEED FORWARD NETWORK 
class FeedForward(nn.Module):
    def __init__(self,config):
       super().__init__()
       self.layers=nn.Sequential(
           nn.Linear(config['emb_dim'],4*config['emb_dim']),#EXPANTION
           GELU(),#ACTIVATION
           nn.Linear(4*config['emb_dim'],config['emb_dim']),#CONTRACTION
       )

    def forward(self,x):  
        return self.layers(x)

# 4.MULTIHEAD ATTENTION
class MultiHeadAttention(nn.Module):

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()

        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.Wq = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.Wk = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.Wv = nn.Linear(d_in, d_out, bias=qkv_bias)

        self.dropout = nn.Dropout(dropout)

        # ❗ FIX: input dim = d_out (after combining heads)
        self.out_proj = nn.Linear(d_out, d_out, bias=qkv_bias)

        # Causal mask
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)

        # Split into heads
        Q = Q.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        attn_scores = Q @ K.transpose(2, 3)
        attn_scores = attn_scores / (self.head_dim ** 0.5)

        # Apply causal mask
        mask_bool = self.mask[:num_tokens, :num_tokens].bool()
        attn_scores = attn_scores.masked_fill(mask_bool, float("-inf"))

        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Context vector
        context = (attn_weights @ V).transpose(1, 2)
        context = context.contiguous().view(b, num_tokens, self.d_out)

        return self.out_proj(context)



class TransformerBlock(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.att=MultiHeadAttention(
            d_in=config['emb_dim'],
            d_out=config['emb_dim'],
            context_length=config['context_length'],
            num_heads=config['n_heads'],
            dropout=config['drop_rate'], 
            qkv_bias=config['qkv_bias']
        )
        self.ff=FeedForward(config)
        self.norm1=LayerNorm(config['emb_dim'])
        self.norm2=LayerNorm(config['emb_dim'])
        self.drop_shortcut=nn.Dropout(config['drop_rate'])
    
    def forward(self,x):
        # Shortcut connection for attention blocks 
        shortcut=x
        # normalization
        x=self.norm1(x)
        # attention 
        x=self.att(x)
        # drop shortcut
        x=self.drop_shortcut(x)
        x=x + shortcut   # Add original input back

        # Shortcut connection for feed forward block
        shortcut=x
        # normalization
        x=self.norm2(x)
        # attention 
        x=self.ff(x)
        # drop shortcut
        x=self.drop_shortcut(x)
        x=x + shortcut   # Add original input back

        return x

# TEST 
torch.manual_seed(123)
x=torch.rand(2,4,768)#A  input shape  torch.Size([2, 4, 768])
block=TransformerBlock(GPT_CONFIG_124M)
output=block(x) #Output shape  torch.Size([2, 4, 768])

# input   tensor([[[0.2961, 0.5166, 0.2517,  ..., 0.9541, 0.8567, 0.4604],
#          [0.2238, 0.3047, 0.3019,  ..., 0.5465, 0.4532, 0.7598],
#          [0.6945, 0.2478, 0.4111,  ..., 0.8838, 0.4898, 0.5963],
#          [0.0890, 0.7804, 0.9223,  ..., 0.4507, 0.6357, 0.5833]],

#         [[0.5716, 0.9297, 0.3396,  ..., 0.0477, 0.4564, 0.2797],
#          [0.0936, 0.2211, 0.3806,  ..., 0.3948, 0.4545, 0.4536],
#          [0.6788, 0.1741, 0.2084,  ..., 0.5557, 0.5930, 0.0959],
#          [0.3894, 0.4083, 0.0662,  ..., 0.9861, 0.9341, 0.1319]]])     
# Output   tensor([[[ 0.3110,  0.6988,  0.0345,  ...,  1.5609,  0.7526,  0.4869],
#          [ 0.5515, -0.1763, -0.0076,  ...,  0.5177,  0.3721,  0.6320], 
#          [ 0.5628,  0.1592,  0.0479,  ...,  1.0993,  0.3239,  0.4245], 
#          [-0.2638,  0.7804,  0.5115,  ...,  0.7668,  0.4899,  0.5428]],

#         [[ 0.0337,  0.5356,  0.1099,  ...,  0.3724,  0.3196, -0.0696], 
#          [-0.0855,  0.4489,  0.2067,  ...,  0.6980,  0.0771,  0.6215], 
#          [ 0.5284, -0.1347, -0.1536,  ...,  0.6008,  0.5952, -0.5505], 
#          [ 0.2500,  0.5422,  0.3655,  ...,  1.2397,  1.1822,  0.0229]]],
#        grad_fn=<AddBackward0>)