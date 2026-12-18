from matplotlib.colors import ListedColormap
from pyparsing import Regex
import torch
from matplotlib import pyplot as plt
from resTest_2D_analysis import Linear_2D, Region_2
from resTest_model import ResNet

r = Region_2([[ 0.7963, -0.0443],
        [ 0.7184, -0.2711],
        [-0.0439, -0.7167],
        [-0.7963,  0.0443],
        [-0.7184,  0.2711],
        [ 0.0439,  0.7167]])
l = Linear_2D([0.62,-0.21,-0.5])
rr = r/l
for ri,i in zip(rr,range(len(rr))):
    
    if ri != None:
        ri.plot()
    else:
        plt.plot([0,0])
        plt.fill([0,0])
plt.show()
# assert 0<=t and t<=1, f"{t=}"
#            ^^^^^^^^^^^^^
# AssertionError: t=tensor([inf], device='cuda:0')
# division on tensor(, device='cuda:0')
