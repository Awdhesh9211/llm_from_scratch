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
# 6. COMPLETE GPT MODEL
# ---------------------------------------------------------
class MyGPT(nn.Module):
    def __init__(self, config):
        super().__init__()

        # ===============================
        # TOKEN EMBEDDING
        # ===============================
        # Token IDs → dense vectors (word meaning capture)
        self.tok_emb = nn.Embedding(
            config['vocab_size'],     # total tokens
            config['emb_dim']         # embedding size
        )

        # ===============================
        # POSITIONAL EMBEDDING
        # ===============================
        # Token position (0,1,2...) ka sense dene ke liye
        self.pos_emb = nn.Embedding(
            config['context_length'], # max sequence length
            config['emb_dim']
        )

        # ===============================
        # DROPOUT (INPUT LEVEL)
        # ===============================
        # Overfitting kam karne ke liye
        self.drop_emb = nn.Dropout(config['drop_rate'])

        # ===============================
        # TRANSFORMER BLOCK STACK
        # ===============================
        # 12 Transformer blocks (GPT-2 small)
        self.blocks = nn.Sequential(
            *[TransformerBlock(config) for _ in range(config['n_layers'])]
        )

        # ===============================
        # FINAL LAYER NORMALIZATION
        # ===============================
        # Output ko stabilize karta hai
        self.norm_f = LayerNorm(config['emb_dim'])

        # ===============================
        # LANGUAGE MODEL HEAD
        # ===============================
        # Hidden state → vocabulary logits
        self.lm_head = nn.Linear(
            config['emb_dim'],
            config['vocab_size'],
            bias=False
        )

    def forward(self, idx):
        """
        idx shape: (batch_size, seq_len)
        """

        # Batch size & sequence length
        b, t, = idx.shape

        # ===============================
        # POSITION IDS CREATE
        # ===============================
        # [0,1,2,...,t-1]
        pos = torch.arange(t, device=idx.device)

        # ===============================
        # TOKEN + POSITION EMBEDDING
        # ===============================
        tok_emb = self.tok_emb(idx)      # (b, t, emb_dim)
        pos_emb = self.pos_emb(pos)      # (t, emb_dim)

        # Token + position info combine
        x = tok_emb + pos_emb

        # Dropout apply
        x = self.drop_emb(x)

        # ===============================
        # TRANSFORMER STACK
        # ===============================
        x = self.blocks(x)

        # ===============================
        # FINAL NORMALIZATION
        # ===============================
        x = self.norm_f(x)

        # ===============================
        # LOGITS GENERATION
        # ===============================
        logits = self.lm_head(x)         # (b, t, vocab_size)

        return logits
    

# Test
tokenizer=tiktoken.get_encoding("gpt2")
torch.set_printoptions(sci_mode=False)
batch=[]
txt="Every effort moves you"
text1="Every day holds a"
batch.append(torch.tensor(tokenizer.encode(txt)))
batch.append(torch.tensor(tokenizer.encode(txt)))
batch=torch.stack(batch,dim=0)

model=MyGPT(GPT_CONFIG_124M)
out=model(batch)
# tensor([[[ 0.8936, -0.4967,  0.8005,  ..., -0.3026, -1.2139, -0.1381],
#          [ 0.5071, -0.2211, -0.7089,  ..., -0.3861, -0.4860, -0.5686],
#          [ 0.3946,  0.5085, -0.9348,  ...,  0.4287, -1.2072, -0.5089],
#          [-0.6198,  0.0595,  0.9553,  ..., -0.2148, -0.5056,  1.1284]],

#         [[ 1.2075, -0.3175,  1.0362,  ..., -0.0562, -0.0387, -0.5699],
#          [ 0.3467,  0.1255, -0.6444,  ..., -0.6259, -0.1628, -0.4261],
#          [ 0.4938,  0.4912, -0.4095,  ...,  0.5031, -1.2265, -0.3922],
#          [-0.6002, -0.0561,  0.4694,  ...,  0.1177, -0.3156,  0.4427]]],
#        grad_fn=<UnsafeViewBackward0>)
# torch.Size([2, 4, 50257])
def model_summary(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params =total_params - sum(p.numel() for p in model.lm_head.parameters())

    total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    size_mb = total_bytes / (1024 ** 2)
    size_gb = size_mb / 1024

    print(f"Total parameters     : {total_params:,}")
    print(f"Trainable parameters : {trainable_params:,}")
    print(f"Model size           : {size_mb:.2f} MB ({size_gb:.2f} GB)")

model_summary(model)
