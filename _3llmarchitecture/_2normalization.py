import torch.nn as nn  
import torch 

torch.manual_seed(123)
input_layer=torch.randn(2,5)
# tensor([[-0.1115,  0.1204, -0.3696, -0.2404, -1.1969],
#         [ 0.2093, -0.9724, -0.7550,  0.3239, -0.1085]])
out_layer=nn.Sequential(nn.Linear(5,6),nn.ReLU())(input_layer)
# tensor([[0.2260, 0.3470, 0.0000, 0.2216, 0.0000, 0.0000],
#         [0.2133, 0.2394, 0.0000, 0.5198, 0.3297, 0.0000]],
#        grad_fn=<ReluBackward0>)
mean=out_layer.mean(dim=-1,keepdim=True)
# tensor([[0.1324],
#         [0.2170]], grad_fn=<MeanBackward1>)
var=out_layer.var(dim=-1,keepdim=True)
# tensor([[0.0231],
#         [0.0398]], grad_fn=<VarBackward0>) 

# NORMALIZE
nor_out=(out_layer-mean)/torch.sqrt(var)
# tensor([[ 0.6159,  1.4126, -0.8719,  0.5872, -0.8719, -0.8719],
#         [-0.0189,  0.1121, -1.0876,  1.5173,  0.5647, -1.0876]],
#        grad_fn=<DivBackward0>)

meanN=nor_out.mean(dim=-1,keepdim=True)
torch.set_printoption(sci_mode=False)
# tensor([[9.9341e-09],
#         [0.0000e+00]], grad_fn=<MeanBackward1>)
varN=nor_out.var(dim=-1,keepdim=True)
# tensor([[1.0000],
#         [1.0000]], grad_fn=<VarBackward0>)