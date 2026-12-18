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

raceback (most recent call last):
  File "e:\tugas\4_1\SpecialTopic\src\resTest_2D_analysis.py", line 415, in <module>
    region, hyperlinear= get_InitialRegion_2D(10)
                         ^^^^^^^^^^^^^^^^^^^^^^^^
  File "e:\tugas\4_1\SpecialTopic\src\resTest_2D_analysis.py", line 392, in get_InitialRegion_2D
    region,_ = region/Linear_2D([u[k].item(),v[k].item(),0.5])
               ~~~~~~^~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  File "e:\tugas\4_1\SpecialTopic\src\resTest_2D_analysis.py", line 263, in __truediv__
    value = linear(torch.stack(x,0))
                   ^^^^^^^^^^^^^^^^
  File "C:\Users\ruima\miniforge3\envs\scrfd\Lib\site-packages\torch\utils\_device.py", line 122, i
n __torch_function__
    return func(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^
RuntimeError: stack expects a non-empty TensorList
division on tensor([[-0.4258, -1.0007],
        [ 1.1372, -1.1334],
        [ 0.4258,  1.0007],
        [-1.1372,  1.1334]], device='cuda:0')
by[-0.025*x  +0.22*y  -0.5]



