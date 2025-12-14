# PyTorch ka neural network module import
import torch.nn as nn

# Core torch library for tensors & math
import torch

# GPT tokenizer library (abhi use nahi hua but future pipeline ke liye)
import tiktoken


# ================================
# GPT MODEL CONFIGURATION
# ================================
# Ye dictionary GPT-2 (124M) jaisa architecture define karti hai
GPT_CONFIG_124M = {
    "vocab_size": 50257,        # Total tokens in vocabulary
    "context_length": 1024,     # Max sequence length (positional limit)
    "emb_dim": 768,             # Embedding dimension (model width)
    "n_heads": 12,              # Number of attention heads
    "n_layers": 12,             # Number of transformer blocks
    "drop_rate": 0.1,           # Dropout probability (regularization)
    "qkv_bias": False           # QKV projection me bias use karna hai ya nahi
}


# =========================================================
# COMPONENTS OF TRANSFORMER
# =========================================================

# ---------------------------------------------------------
# 1. LAYER NORMALIZATION
# ---------------------------------------------------------
class LayerNorm(nn.Module):
    def __init__(self, emb_dim, eps=1e-5):
        super().__init__()

        # Small value to avoid divide by zero during normalization
        self.eps = eps

        # Learnable scale parameter (gamma)
        self.scale = nn.Parameter(torch.ones(emb_dim))

        # Learnable shift parameter (beta)
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        # Har token ke embedding ka mean nikal rahe hain
        mean = x.mean(dim=-1, keepdim=True)

        # Variance calculate (unbiased=False for population variance)
        var = x.var(dim=-1, keepdim=True, unbiased=False)

        # Normalize input: (x - mean) / sqrt(var + eps)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)

        # Scale + shift apply (learnable)
        return self.scale * norm_x + self.shift


# ---------------------------------------------------------
# 2. GELU ACTIVATION FUNCTION
# ---------------------------------------------------------
class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # GELU ka approximate formula (GPT-2 style)
        # Smooth activation hai, ReLU se better for transformers
        return 0.5 * x * (
            1 + torch.tanh(
                torch.sqrt(torch.tensor(2.0 / torch.pi)) *
                (x + 0.044715 * torch.pow(x, 3))
            )
        )


# ---------------------------------------------------------
# 3. FEED FORWARD NETWORK (FFN)
# ---------------------------------------------------------
class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()

        # Sequential block banaya: Linear -> GELU -> Linear
        self.layers = nn.Sequential(
            # Expansion layer: emb_dim → 4 * emb_dim
            nn.Linear(config['emb_dim'], 4 * config['emb_dim']),

            # Non-linearity introduce karta hai
            GELU(),

            # Contraction layer: 4 * emb_dim → emb_dim
            nn.Linear(4 * config['emb_dim'], config['emb_dim']),
        )

    def forward(self, x):
        # Feed forward network apply kar rahe hain
        return self.layers(x)


# ---------------------------------------------------------
# 4. MULTI-HEAD SELF ATTENTION
# ---------------------------------------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()

        # Ensure output dimension heads se divide ho sake
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads

        # Har head ka dimension
        self.head_dim = d_out // num_heads

        # Query projection matrix
        self.Wq = nn.Linear(d_in, d_out, bias=qkv_bias)

        # Key projection matrix
        self.Wk = nn.Linear(d_in, d_out, bias=qkv_bias)

        # Value projection matrix
        self.Wv = nn.Linear(d_in, d_out, bias=qkv_bias)

        # Dropout for attention weights
        self.dropout = nn.Dropout(dropout)

        # Output projection (heads combine karne ke baad)
        self.out_proj = nn.Linear(d_out, d_out, bias=qkv_bias)

        # Causal mask (future tokens ko block karne ke liye)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        # Batch size, token count, embedding dim
        b, num_tokens, d_in = x.shape

        # Query, Key, Value calculate
        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)

        # Heads me split + transpose
        Q = Q.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        attn_scores = Q @ K.transpose(2, 3)

        # Scale by sqrt(head_dim) for stability
        attn_scores = attn_scores / (self.head_dim ** 0.5)

        # Causal masking (future tokens invisible)
        mask_bool = self.mask[:num_tokens, :num_tokens].bool()
        attn_scores = attn_scores.masked_fill(mask_bool, float("-inf"))

        # Softmax to get attention weights
        attn_weights = torch.softmax(attn_scores, dim=-1)

        # Dropout for regularization
        attn_weights = self.dropout(attn_weights)

        # Weighted sum of values
        context = (attn_weights @ V).transpose(1, 2)

        # Heads merge kar ke original dimension me lao
        context = context.contiguous().view(b, num_tokens, self.d_out)

        # Final linear projection
        return self.out_proj(context)


# ---------------------------------------------------------
# 5. TRANSFORMER BLOCK
# ---------------------------------------------------------
class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()

        # Multi-head attention layer
        self.att = MultiHeadAttention(
            d_in=config['emb_dim'],
            d_out=config['emb_dim'],
            context_length=config['context_length'],
            num_heads=config['n_heads'],
            dropout=config['drop_rate'],
            qkv_bias=config['qkv_bias']
        )

        # Feed forward network
        self.ff = FeedForward(config)

        # Pre-normalization layers
        self.norm1 = LayerNorm(config['emb_dim'])
        self.norm2 = LayerNorm(config['emb_dim'])

        # Dropout for residual connections
        self.drop_shortcut = nn.Dropout(config['drop_rate'])

    def forward(self, x):
        # ---- Attention block ----
        shortcut = x                     # Residual save
        x = self.norm1(x)                # Pre-LN
        x = self.att(x)                  # Self-attention
        x = self.drop_shortcut(x)        # Dropout
        x = x + shortcut                 # Residual connection

        # ---- Feed Forward block ----
        shortcut = x                     # Residual save
        x = self.norm2(x)                # Pre-LN
        x = self.ff(x)                   # FFN
        x = self.drop_shortcut(x)        # Dropout
        x = x + shortcut                 # Residual connection

        return x


# ---------------------------------------------------------
# TEST RUN
# ---------------------------------------------------------
torch.manual_seed(123)                  # Reproducibility ke liye seed

# Dummy input: batch=2, tokens=4, emb_dim=768
x = torch.rand(2, 4, 768)

# Transformer block create
block = TransformerBlock(GPT_CONFIG_124M)

# Forward pass
output = block(x)

# Output shape: torch.Size([2, 4, 768])
