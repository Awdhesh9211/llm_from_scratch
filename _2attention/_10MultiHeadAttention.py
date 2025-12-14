import torch
import torch.nn as nn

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


# input embeddings
inputs = torch.tensor(
    [[0.43, 0.15, 0.89],  # Your (x1)
     [0.55, 0.87, 0.66],  # journey
     [0.57, 0.87, 0.66],  # starts
     [0.22, 0.58, 0.33],  # with
     [0.77, 0.25, 0.10],  # one
     [0.05, 0.80, 0.55]]  # step (x6)
)

batch = torch.stack((inputs, inputs), dim=0)  # [2, 6, 3]

context_length = batch.shape[1]
d_in = inputs.shape[1]
d_out = 2

mha = MultiHeadAttention(
    d_in=d_in,
    d_out=d_out,
    context_length=context_length,
    dropout=0.0,
    num_heads=2
)

context_vecs = mha(batch)
# tensor([[[ 0.1381, -0.0053],
#          [ 0.2602,  0.1001],
#          [ 0.3034,  0.1388],
#          [ 0.2867,  0.1372],
#          [ 0.2925,  0.1628],
#          [ 0.2833,  0.1494]],

#         [[ 0.1381, -0.0053],
#          [ 0.2602,  0.1001],
#          [ 0.3034,  0.1388],
#          [ 0.2867,  0.1372],
#          [ 0.2925,  0.1628],
#          [ 0.2833,  0.1494]]], grad_fn=<UnsafeViewBackward0>)
# torch.Size([2, 6, 2])