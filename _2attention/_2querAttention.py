import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# input embeddings
inputs = torch.tensor(
    [[0.43, 0.15, 0.89],  # Your (x1)
     [0.55, 0.87, 0.66],  # journey
     [0.57, 0.87, 0.66],  # starts
     [0.22, 0.58, 0.33],  # with
     [0.77, 0.25, 0.10],  # one
     [0.05, 0.80, 0.55]]  # step (x6)
)

# corresponding words
words = ['Your', 'journey', 'starts', 'with', 'one', 'step']

# extract coordinates
x_coords = inputs[:, 0].numpy()
y_coords = inputs[:, 1].numpy()
z_coords = inputs[:, 2].numpy()

# create a 3D plot
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# plot words in 3D space
for x, y, z, word in zip(x_coords, y_coords, z_coords, words):
    ax.scatter(x, y, z)
    ax.text(x, y, z, word, fontsize=10)

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')

# plt.title('3D Plot of Word Embeddings')
# plt.show()

# QUERY VECTOR
query=inputs[1]
attn_scores_2=torch.empty(inputs.shape[0])

for i,x_i in enumerate(inputs):
    attn_scores_2[i]=torch.dot(x_i,query)

print(attn_scores_2)
# tensor([0.9544, 1.4950, 1.5060, 0.8434, 0.7070, 1.0865])

# ALWAYS POSITIVE
# NORMALIZATIONN 1: NOT PREFERRED
att_percentage=attn_scores_2/attn_scores_2.sum()
# tensor([0.1448, 0.2268, 0.2284, 0.1279, 0.1072, 0.1648]) TOTAL   tensor(1.)
print(att_percentage,"TOTAL  ",att_percentage.sum())
# NORMALIZATION 2:Naive SOFTMAX
def softmax_naive(x):
    return torch.exp(x)/torch.exp(x).sum(dim=0)

attn_wt_2_naive=softmax_naive(attn_scores_2)
print("Attention wieght => ",attn_wt_2_naive)
print(attn_wt_2_naive,"TOTAL  ",attn_wt_2_naive.sum())
# NORMALIZATION 3: rECOMMENDEED
pytorch_attn_score=torch.softmax(attn_scores_2,dim=0)
print("PYTORCH ATTENTION wieght => ",pytorch_attn_score)
print(attn_wt_2_naive,"TOTAL  ",pytorch_attn_score.sum())