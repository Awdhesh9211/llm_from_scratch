import torch

def compute_all_context_vectors(inputs):
    """
    inputs: tensor of shape (N, D)
    returns:
        - inputs (same)
        - all_context_vectors (N, D)
    """

    num_tokens = inputs.shape[0]
    dim = inputs.shape[1]

    all_context_vectors = torch.zeros((num_tokens, dim))

    # iterate over each token as query
    for q_index in range(num_tokens):

        # Step 1: Select Query
        query = inputs[q_index]

        # Step 2: Compute attention scores (dot products)
        attn_scores = torch.tensor([torch.dot(x_i, query) for x_i in inputs])

        # Step 3: Apply softmax
        attn_weights = torch.softmax(attn_scores, dim=0)

        # Step 4: Compute context vector
        context_vec = torch.zeros(dim)
        for i, x_i in enumerate(inputs):
            context_vec += attn_weights[i] * x_i

        # store for this query
        all_context_vectors[q_index] = context_vec

    return inputs, all_context_vectors



# -----------------------------------------
# ORIGINAL INPUTS
# -----------------------------------------
inputs = torch.tensor(
    [[0.43, 0.15, 0.89],
     [0.55, 0.87, 0.66],
     [0.57, 0.87, 0.66],
     [0.22, 0.58, 0.33],
     [0.77, 0.25, 0.10],
     [0.05, 0.80, 0.55]]
)

# RUN
inputs_out, all_context = compute_all_context_vectors(inputs)

print("=== INPUT EMBEDDINGS ===")
print(inputs_out)

print("\n=== CONTEXT VECTORS FOR EACH WORD ===")
print(all_context)
