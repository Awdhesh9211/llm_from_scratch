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

plt.title('3D Plot of Word Embeddings')
plt.show()
