import torch
import torch.nn as nn

class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # GELU ka deep idea:
        # ReLU jaise hard decision nahi leta (ON / OFF)
        # Yeh bolta hai: "kitni probability hai ki yeh x useful hai?"

        # 0.5 * x → output ka base contribution
        # tanh(...) → smooth probability curve banata hai
        # sqrt(2/pi) → Gaussian distribution se aata hai
        # 0.044715 * x^3 → curve ko aur accurate banata hai

        # Final meaning:
        # x ko uski importance (confidence) se multiply kar do
        return 0.5 * x * (
            1 + torch.tanh(
                torch.sqrt(torch.tensor(2.0 / torch.pi)) *
                (x + 0.044715 * torch.pow(x, 3))
            )
        )


relu = nn.ReLU()
gelu = GELU()

x = torch.linspace(-3, 3, 10)

# ReLU ka deep meaning:
# x < 0 → bilkul zero (signal kill)
# x > 0 → poora pass
y_relu = relu(x)

# GELU ka deep meaning:
# negative x → poora zero nahi, thoda contribution
# small positive x → thoda weight
# large positive x → full confidence
y_gelu = gelu(x)

print("Input:", x)
print("ReLU Output:", y_relu)
print("GELU Output:", y_gelu)

# ReLU decides "pass ya fail"
# GELU decides "kitna pass karna hai"
