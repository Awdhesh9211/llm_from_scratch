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
# tensor([[[0.4300, 0.1500, 0.8900],
#          [0.5500, 0.8700, 0.6600],
#          [0.5700, 0.8700, 0.6600],
#          [0.2200, 0.5800, 0.3300],
#          [0.7700, 0.2500, 0.1000],
#          [0.0500, 0.8000, 0.5500]],

#         [[0.4300, 0.1500, 0.8900],
#          [0.5500, 0.8700, 0.6600],
#          [0.5700, 0.8700, 0.6600],
#          [0.2200, 0.5800, 0.3300],
#          [0.7700, 0.2500, 0.1000],
#          [0.0500, 0.8000, 0.5500]]])
d_in=inputs.shape[1]# row =3
d_out=2 #col =2 
torch.manual_seed(123)
context_length=batch.shape[1] #6
ca=CausalAttention(d_in,d_out,context_length,dropout=0.0)
context_vecs=ca.forward(batch)
print(context_vecs)