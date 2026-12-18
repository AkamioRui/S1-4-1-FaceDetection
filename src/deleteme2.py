from matplotlib.colors import ListedColormap
import torch
from matplotlib import pyplot as plt
import resTest_2D_analysis 

r = resTest_2D_analysis.Region_2([
    [ 0.7223, -0.5158],
    [ 0.8667,  0.5474],
    [ 0.7771,  0.6742],
    [ 0.6671,  0.8073],
    [-0.7223,  0.5158],
    [-0.8667, -0.5474],
    [-0.7771, -0.6742],
    [-0.6671, -0.8073]])
l = resTest_2D_analysis.Linear_2D([-0.4,-0.28,-0.5])
# self.region.shape=torch.Size([2, 2]) should be (>3,2)
division on tensor(, device='cuda:0')
by[-0.4*x  -0.28*y  -0.5]

# [+0.5*x  -0.098*y  -0.5]
r2 = r/resTest_2D_analysis.Linear_2D([0.5,-0.098,-0.5])
for x in r2:
    if x != None:
        x.showPlot()
plt.show()
# d = torch.arange(-10,10,0.01)
# x = d.unsqueeze(0).repeat([d.shape[0],1])
# y = d.flip(0).unsqueeze(1).repeat([1,d.shape[0]])
# grid = torch.stack([x,y],2)

# cmap=ListedColormap([(0.,0.,0.,1.),(0.,0.,0.,0.)])
# extent=(d[0].item(),d[-1].item(),d[0].item(),d[-1].item())
# plt.imshow(grid @ torch.tensor([0.036, 0.37])>0,cmap=cmap,extent=extent) # [0.036*x  +0.37*y 
# # plt.imshow(grid @ torch.tensor([-0.11, 0.6])>0,cmap=cmap,extent=extent) # [0.036*x  +0.37*y 
# plt.imshow(grid @ torch.tensor([-0.032, -0.29])>0,cmap=cmap,extent=extent) # [0.036*x  +0.37*y 

# # plt.fill(d,-0.036*d/0.37) # [0.036*x  +0.37*y 
# # plt.plot(d,-0.11*d/0.6) # [-0.11*x  +0.6*y 
# # plt.plot(d,-0.032*d/0.29) # [-0.032*x  -0.29*y 
# plt.show()



