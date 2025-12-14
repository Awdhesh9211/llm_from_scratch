import torch.nn as nn 
import torch
class SelfAttention_V2(nn.Module):

    def __init__(self,d_in,d_out,qkv_bias=False):
        super().__init__()
        self.Wq=nn.Linear(d_in,d_out,bias=qkv_bias)
        self.Wk=nn.Linear(d_in,d_out,bias=qkv_bias)
        self.Wv=nn.Linear(d_in,d_out,bias=qkv_bias)


    def forward(self,x):
        Q=self.Wq(x)    
        K=self.Wk(x)
        V=self.Wv(x)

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

sa_v2=SelfAttention_V2(d_in,d_out)

# Causal Attention 
Qs=sa_v2.Wq(inputs)
Ks=sa_v2.Wk(inputs)
Vs=sa_v2.Wv(inputs)

attn_sc=Qs @ Ks.T
# STEP1 : apply softmax 
attn_wt=torch.softmax(attn_sc/Ks.shape[-1]**0.5,dim=1)
# tensor([[0.1631, 0.1717, 0.1712, 0.1680, 0.1447, 0.1814],
#         [0.1676, 0.1650, 0.1648, 0.1687, 0.1639, 0.1700],
#         [0.1676, 0.1650, 0.1649, 0.1686, 0.1640, 0.1699],
#         [0.1681, 0.1643, 0.1642, 0.1682, 0.1680, 0.1673],
#         [0.1657, 0.1683, 0.1685, 0.1647, 0.1690, 0.1637],
#         [0.1689, 0.1628, 0.1626, 0.1700, 0.1654, 0.1703]],
#        grad_fn=<SoftmaxBackward0>)
# STEP2 : mask 0's woth upper diagonal 
context_length=attn_sc.shape[0]
# NOT GOOD WAY USE INFINITIV trangular matrx 
# mask_simple=torch.tril(torch.ones(context_length,context_length))
# tensor([[1., 0., 0., 0., 0., 0.],
#         [1., 1., 0., 0., 0., 0.],
#         [1., 1., 1., 0., 0., 0.],
#         [1., 1., 1., 1., 0., 0.],
#         [1., 1., 1., 1., 1., 0.],
#         [1., 1., 1., 1., 1., 1.]])
# mask_attn=attn_wt*mask_simple
# tensor([[0.1689, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
#         [0.1647, 0.1657, 0.0000, 0.0000, 0.0000, 0.0000],
#         [0.1648, 0.1657, 0.1657, 0.0000, 0.0000, 0.0000],
#         [0.1644, 0.1667, 0.1667, 0.1672, 0.0000, 0.0000],
#         [0.1692, 0.1663, 0.1662, 0.1663, 0.1649, 0.0000],
#         [0.1624, 0.1664, 0.1665, 0.1679, 0.1710, 0.1658]],
#        grad_fn=<MulBackward0>)

# NEW WAY 
mask=torch.triu(torch.ones(context_length,context_length),diagonal=1)
masked=attn_sc.masked_fill(mask.bool(),-torch.inf)
# tensor([[ 0.0980,    -inf,    -inf,    -inf,    -inf,    -inf],
#         [ 0.1095,  0.1188,    -inf,    -inf,    -inf,    -inf],
#         [ 0.1100,  0.1192,  0.1148,    -inf,    -inf,    -inf],
#         [ 0.0593,  0.0614,  0.0587,  0.0473,    -inf,    -inf],
#         [ 0.0384,  0.0341,  0.0318,  0.0297, -0.0697,    -inf],
#         [ 0.0842,  0.0925,  0.0893,  0.0681, -0.0870,  0.1501]],
#        grad_fn=<MaskedFillBackward0>)
# STEP3 :  NORMALISE 
# row_sums=mask_attn.sum(dim=1,keepdim=True)
# mask_attn_norm=mask_attn/row_sums
# tensor([[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
#         [0.5151, 0.4849, 0.0000, 0.0000, 0.0000, 0.0000],
#         [0.3472, 0.3264, 0.3264, 0.0000, 0.0000, 0.0000],
#         [0.2597, 0.2489, 0.2489, 0.2425, 0.0000, 0.0000],
#         [0.2167, 0.2012, 0.2012, 0.1923, 0.1886, 0.0000],
#         [0.1721, 0.1673, 0.1673, 0.1644, 0.1627, 0.1663]],
#        grad_fn=<DivBackward0>)   not good way 
# STEP3 : done with infinitive and softmax 
attn_wts=torch.softmax(masked/Ks.shape[-1]**0.5,dim=1)
# tensor([[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
#         [0.5018, 0.4982, 0.0000, 0.0000, 0.0000, 0.0000],
#         [0.3356, 0.3322, 0.3321, 0.0000, 0.0000, 0.0000],
#         [0.2450, 0.2521, 0.2520, 0.2510, 0.0000, 0.0000],
#         [0.2120, 0.1941, 0.1942, 0.1962, 0.2034, 0.0000],
#         [0.1586, 0.1700, 0.1699, 0.1683, 0.1617, 0.1716]],
#        grad_fn=<SoftmaxBackward0>)
# STEP 4: use dropout for overfitting 
dropout=torch.nn.Dropout(0.5)#A
# emaple=torch.ones(6,6)#B
# tensor([[0., 0., 2., 2., 2., 0.],
#         [0., 2., 0., 2., 2., 2.],
#         [0., 2., 0., 0., 0., 2.],
#         [0., 2., 2., 0., 2., 0.],
#         [2., 2., 0., 0., 2., 0.],
#         [0., 2., 2., 2., 0., 0.]])
# print(dropout(attn_wts))
# tensor([[0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
#         [0.0000, 0.9865, 0.0000, 0.0000, 0.0000, 0.0000],
#         [0.0000, 0.6611, 0.0000, 0.0000, 0.0000, 0.0000],
#         [0.5041, 0.4948, 0.4938, 0.0000, 0.0000, 0.0000],
#         [0.0000, 0.0000, 0.3975, 0.4125, 0.0000, 0.0000],
#         [0.3359, 0.3305, 0.0000, 0.3378, 0.3227, 0.0000]],
#        grad_fn=<MulBackward0>)