from typing import NamedTuple, TypedDict

from matplotlib.colors import ListedColormap
from pyparsing import Regex, line
import torch
from matplotlib import pyplot as plt
from resTest_2D_analysis import HyperLinear_2D,Linear_2D, Region_2D
from resTest_model import ResNet

# r = Region_2([[ 0.7963, -0.0443],
#         [ 0.7184, -0.2711],
#         [-0.0439, -0.7167],
#         [-0.7963,  0.0443],
#         [-0.7184,  0.2711],
#         [ 0.0439,  0.7167]])
# l = Linear_2D([0.62,-0.21,-0.5])
# rr = r/l
# for ri,i in zip(rr,range(len(rr))):
    
#     if ri != None:
#         ri.plot()
#     else:
#         plt.plot([0,0])
#         plt.fill([0,0])
# plt.show()

# linear_layer = [m for m in ResNet([4,4,4]).linear.modules() if isinstance(m,torch.nn.Linear)]
# print(f"{linear_layer[0].weight.shape=}")

# a = HyperLinear_2D(torch.zeros(0,3))
# b = HyperLinear_2D(torch.cat([a.linear,torch.zeros(1,3)],0))
# print(a)
# print(b)

import matplotlib

plt.figure().set
plt.plot([],label="ho")
plt.legend()
plt.show()

