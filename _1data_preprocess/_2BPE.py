import importlib
import tiktoken

print("Tiktoken version :",importlib.import_module("tiktoken").__version__)   

tokenizer = tiktoken.get_encoding("gpt2")

text="Hello, how are you doing today? <|endofText|> I hope you're having a great day!"
tokenizer_output = tokenizer.encode(text)
print("Tokenizer output :",tokenizer_output)
print("Decoded text :",tokenizer.decode(tokenizer_output))


# Expected Output:
print("encode:",tokenizer.decode([7155, 9375, 293, 450]))