import torch.nn as nn 
import torch
class SelfAttention_V1(nn.Module):

    def __init__(self,d_in,d_out):
        super().__init__()
        self.Wq=nn.Parameter(torch.rand(d_in,d_out))
        self.Wk=nn.Parameter(torch.rand(d_in,d_out))
        self.Wv=nn.Parameter(torch.rand(d_in,d_out))


    def forward(self,x):
        Q=x @ self.Wq
        K=x @ self.Wk
        V=x @ self.Wv

        attn_scores=Q @ K.T # omega 
        attn_wt=torch.softmax(attn_scores/K.shape[-1]**0.5,dim=1) # scale and normalize 
        context_vec=attn_wt @ V
        return context_vec

# input embeddings
inputs = torch.tensor(
    [[0.43, 0.15, 0.89],  # Your (x1)
     [0.55, 0.87, 0.66],  # journey
     [0.57, 0.87, 0.66],  # starts
     [0.22, 0.58, 0.33],  # with
     [0.77, 0.25, 0.10],  # one
     [0.05, 0.80, 0.55]]  # step (x6)
)

d_in=inputs.shape[1]# row =3
d_out=2 #col =2 

self_attention=SelfAttention_V1(d_in,d_out)
context_vector=self_attention.forward(inputs)

print(context_vector)
# tensor([[0.4658, 0.3253],
#         [0.4717, 0.3288],
#         [0.4721, 0.3290],
#         [0.4566, 0.3196],
#         [0.4593, 0.3204],
#         [0.4597, 0.3219]], grad_fn=<MmBackward0>)
