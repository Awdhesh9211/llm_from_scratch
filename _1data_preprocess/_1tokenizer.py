import re

# Special token regex
SPECIAL_TOKENS = r"(<\|endofText\|>|<\|unk\|>)"

TOKEN_REGEX = rf"{SPECIAL_TOKENS}|([,.:;?_!'\"()\']|--|\s)"

class TokenizerV1:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    def encode(self, text):
        tokens = re.split(TOKEN_REGEX, text)

        # Clean + remove empty
        tokens = [t for t in tokens if t and t.strip()]

        # Replace unknowns
        tokens = [t if t in self.str_to_int else "<|unk|>" for t in tokens]

        return [self.str_to_int[t] for t in tokens]

    def decode(self, ids):
        text = " ".join(self.int_to_str[i] for i in ids)

        # Remove space before punctuation
        text = re.sub(r"\s+([,.:;?\"'()\]])", r"\1", text)
        return text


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
# for t,i in vocab.items():
#     print(t,i)

tokenizer = TokenizerV1(vocab)

# TESTS
text = "It's the last he painted, you know,"
ids = tokenizer.encode(text)
print(ids)
print(tokenizer.decode(ids))

# Test with unknowns
ii = tokenizer.encode("hello How are you <|endofText|> are you good")
print(ii)
print(tokenizer.decode(ii))
