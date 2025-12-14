import torch.nn as nn 
import torch


class CausalAttention(nn.Module):

    def __init__(self,d_in,d_out,context_length,dropout,qkv_bias=False):
        super().__init__()
        self.d_out=d_out
        self.Wq=nn.Linear(d_in,d_out,bias=qkv_bias)
        self.Wk=nn.Linear(d_in,d_out,bias=qkv_bias)
        self.Wv=nn.Linear(d_in,d_out,bias=qkv_bias)
        self.dropout=nn.Dropout(dropout)#New
        self.register_buffer('mask',torch.triu(torch.ones(context_length,context_length),diagonal=1))

    def forward(self,x):
        b, num_tokens,d_in=x.shape #New batch dimension b
        Q=self.Wq(x)    
        K=self.Wk(x)
        V=self.Wv(x)

        attn_sc=Q @ K.transpose(1,2)
        attn_sc.masked_fill(self.mask.bool()[:num_tokens,:num_tokens],-torch.inf) #num_tokens toaccount for case 
        attn_wts=torch.softmax(attn_sc/K.shape[-1]**0.5,dim=1)
        attn_wts=self.dropout(attn_wts)
        
        context_vec=attn_wts @ V
        return context_vec

class MultiHeadAttentionWrapper(nn.Module):
    def __init__(self,d_in,d_out,context_length,dropout,num_heads,qkv_bias=False):
        super().__init__()
        self.heads=nn.ModuleList([CausalAttention(d_in,d_out,context_length,dropout,qkv_bias) for _ in range(num_heads)])

    def forward(self,x):
        return torch.cat([head(x) for head in self.heads],dim=-1)
     

# input embeddings
inputs = torch.tensor(
    [[0.43, 0.15, 0.89],  # Your (x1)
     [0.55, 0.87, 0.66],  # journey
     [0.57, 0.87, 0.66],  # starts
     [0.22, 0.58, 0.33],  # with
     [0.77, 0.25, 0.10],  # one
     [0.05, 0.80, 0.55]]  # step (x6)
)
batch=torch.stack((inputs,inputs),dim=0) #[2,6,3]
context_length=batch.shape[1]
d_in=inputs.shape[1]# row =3
d_out=2 #col =2 

mha=MultiHeadAttentionWrapper(d_in,d_out,context_length,0.0,num_heads=2)

context_vecs=mha.forward(batch)
# print(context_vecs)
# tensor([[[-0.2654, -0.0896, -0.0256, -0.2631],
#          [-0.3213, -0.0971, -0.0267, -0.2646],
#          [-0.3227, -0.0973, -0.0268, -0.2644],
#          [-0.2836, -0.0911, -0.0259, -0.2621],
#          [-0.3007, -0.0929, -0.0306, -0.2497],
#          [-0.2842, -0.0917, -0.0235, -0.2692]],

#         [[-0.2654, -0.0896, -0.0256, -0.2631],
#          [-0.3213, -0.0971, -0.0267, -0.2646],
#          [-0.3227, -0.0973, -0.0268, -0.2644],
#          [-0.2836, -0.0911, -0.0259, -0.2621],
#          [-0.3007, -0.0929, -0.0306, -0.2497],
#          [-0.2842, -0.0917, -0.0235, -0.2692]]], grad_fn=<CatBackward0>)