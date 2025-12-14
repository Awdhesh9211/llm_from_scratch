import importlib
import tiktoken

print("Tiktoken version :",importlib.import_module("tiktoken").__version__)   

# BPE Tokenizer
tokenizer = tiktoken.get_encoding("gpt2")



# STEP 1: PREPROCESS
with open("the-verdict.txt","r",encoding="utf-8") as f:
    raw_text=f.read()


# UNDERSTAND THE TOKENIZER
enc_text=tokenizer.encode(raw_text)
# print("Encoded text sample :",enc_text)
# print("Length of encoded text :",len(enc_text))

# print("Decoded text sample :",tokenizer.decode([40]))
# STEP 2: CREATE INPUT TARGET PAIRS
context_size=4  # how many tokens to consider as input
input_ids = enc_text[:context_size]
target_ids = enc_text[1:context_size+1]

print("Input IDs  :",input_ids)
print("Target IDs :",target_ids)

# STEP 3: SLIDING WINDOW
print("\nSLIDING WINDOW OUTPUTS")
for i in range(1,context_size+1):
    input_ids = enc_text[:i]
    target_ids = enc_text[i]
    print(f"Step {i}:")
    print(" Input:",tokenizer.decode(input_ids)," Output:",tokenizer.decode([target_ids]))