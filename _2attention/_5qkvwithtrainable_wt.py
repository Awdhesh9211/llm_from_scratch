import torch

# input embeddings
inputs = torch.tensor(
    [[0.43, 0.15, 0.89],  # Your (x1)
     [0.55, 0.87, 0.66],  # journey
     [0.57, 0.87, 0.66],  # starts
     [0.22, 0.58, 0.33],  # with
     [0.77, 0.25, 0.10],  # one
     [0.05, 0.80, 0.55]]  # step (x6)
)

x_2=inputs[1] # second vector input
d_in=inputs.shape[1]# row =3
d_out=2 #col =2 


# Q,K,V
torch.manual_seed(123)
Wq=torch.nn.Parameter(torch.rand(d_in,d_out),requires_grad=False)
Wk=torch.nn.Parameter(torch.rand(d_in,d_out),requires_grad=False)
Wv=torch.nn.Parameter(torch.rand(d_in,d_out),requires_grad=False)


# Queries=inputs[1]*Wq
Q=inputs @ Wq
# print("Queries: ",Q,"Shape: ",Q.shape)
# Keys=inputs[1]*Wk
K=inputs @ Wk
# print("Keys: ",K,"Shape: ",K.shape)
# Values=inputs[1]*Wv
V=inputs @ Wq
# print("Values: ",V,"Shape: ",V.shape)

#ATTENTION SCORE 
# indivisual
attn_22=Q[1].dot(K[1])
# print(attn_22)
# one vector
attn_2=Q[1] @ K.T
# print(attn_2)
# for all attention = queries * Keys.Transpose 
attn_score=Q @ K.T
# print(attn_score)

# normalize the attention
# 1)root of dim_keys  and softmax
dim_k=K.shape[1]
attn_weights=torch.softmax(attn_score/torch.sqrt(torch.tensor(dim_k,dtype=torch.float32)),dim=1)
print("ATTENTION WEIGHTS: ",attn_weights)

# CONTEXT VECTOR
context_vectors=torch.zeros((inputs.shape[0],d_out))
for i in range(inputs.shape[0]):
    for j in range(inputs.shape[0]):
        context_vectors[i]+=attn_weights[i][j]*V[j]

print("CONTEXT VECTORS: ",context_vectors)