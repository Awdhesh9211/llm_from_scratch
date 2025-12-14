import torch
import re


# Special token regex
SPECIAL_TOKENS = r"(<\|endofText\|>|<\|unk\|>)"

TOKEN_REGEX = rf"{SPECIAL_TOKENS}|([,.:;?_!'\"()\']|--|\s)"

# STEP 1: PREPROCESS
with open("the-verdict.txt","r",encoding="utf-8") as f:
    raw_text=f.read()



result = [
    t for t in re.split(TOKEN_REGEX, raw_text)
    if t and t.strip()
]

# Add special tokens
all_tokens = sorted(set(result))
all_tokens.extend(["<|endofText|>", "<|unk|>"])

# Build vocab
vocab = {tok: idx for idx, tok in enumerate(all_tokens)}
vocab_size = len(vocab)
output_dim=128  # Embedding dimension
embedding_layer = torch.nn.Embedding(num_embeddings=vocab_size, embedding_dim=output_dim)
# Test embedding layer
print(embedding_layer.weight)  
# tensor([[ 0.4030, -0.1478,  2.3225,  ..., -0.5508, -1.0134,  1.9969],
#         [ 0.6198,  0.7118, -0.7851,  ...,  1.3703, -3.2446, -0.3538],
#         [ 0.9216, -0.4189,  0.6890,  ...,  0.7496, -1.0441, -0.1799],
#         ...,
#         [ 0.3219, -1.2006,  0.8216,  ...,  1.0011, -0.2585, -0.8858],
#         [-0.7531,  0.6425, -0.3155,  ..., -1.0825,  0.9942,  1.5547],
#         [ 0.7481, -0.3339, -0.0631,  ...,  1.2200, -1.4108,  0.3637]],
print(embedding_layer.weight.shape)  
# torch.Size([1132, 128])