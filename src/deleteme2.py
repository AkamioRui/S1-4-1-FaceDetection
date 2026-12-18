from matplotlib.colors import ListedColormap
import torch
from matplotlib import pyplot as plt
import resTest_2D_analysis 

r = resTest_2D_analysis.Region_2([
    [-0.9447,  0.3375],
        [-0.5771,  0.8441],
        [-0.4051,  0.9884],
        [ 0.4623,  0.8728],
        [ 0.5126,  0.8096],
        [ 0.9447, -0.3375],
        [ 0.5771, -0.8441],
        [ 0.4051, -0.9884],
        [-0.4623, -0.8728],
        [-0.5126, -0.8096]])
l = resTest_2D_analysis.Linear_2D([-0.071,-0.54,-0.5]
)
# self.region.shape=torch.Size([2, 2]) should be (>3,2)

r2 = r/l
for r,idx in zip(r2,range(len(r2))):
    if(r !=None):
        # plt.subplot(1,len(r2),1+idx)
        r.plot()
    else:
        # plt.subplot(1,len(r2),1+idx)
        plt.plot([0,0])
        plt.fill([0,0])
plt.show()

# Traceback (most recent call last):
#   File "e:\tugas\4_1\SpecialTopic\src\resTest_2D_analysis.py", line 411, in <module>
#     print(f"{region=}")
#     ^^^^^^^^^^^^^^^^^^^^
#   File "e:\tugas\4_1\SpecialTopic\src\resTest_2D_analysis.py", line 387, in get_InitialRegion_2D
#     region,_ = region/Linear_2D([u[k].item(),v[k].item(),0.5])
#                ~~~~~~^~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   File "e:\tugas\4_1\SpecialTopic\src\resTest_2D_analysis.py", line 262, in __truediv__
#     result.append(Region_2(torch.cat(x)))
#                   ^^^^^^^^^^^^^^^^^^^^^^
#   File "e:\tugas\4_1\SpecialTopic\src\resTest_2D_analysis.py", line 121, in __init__
#     assert self.region.shape[0] >= 3, f"{self.region.shape=} should be (>3,2)"
#            ^^^^^^^^^^^^^^^^^^^^^^^^^
# AssertionError: self.region.shape=torch.Size([2, 2]) should be (>3,2)
# division on tensor([[-0.9447,  0.3375],
#         [-0.5771,  0.8441],
#         [-0.4051,  0.9884],
#         [ 0.4623,  0.8728],
#         [ 0.5126,  0.8096],
#         [ 0.9447, -0.3375],
#         [ 0.5771, -0.8441],
#         [ 0.4051, -0.9884],
#         [-0.4623, -0.8728],
#         [-0.5126, -0.8096]], device='cuda:0')
# by[-0.071*x  -0.54*y  -0.5]



