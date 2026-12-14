from math import e, log, pi, sqrt
from matplotlib import pyplot as plt

from matplotlib.animation import FuncAnimation
from numpy import arange
import torch



f = lambda _x : _x**2 - 3*torch.cos(_x) - 5*torch.cos(10*_x) # objective function
f_grad = lambda _x: 2*_x +3*torch.sin(_x) + 5*torch.sin(10*_x)*10
def F(x:torch.Tensor,t): # homotopy (for visualization)
    k = lambda _x : torch.exp(-(_x*_x)/2)/(sqrt(2*pi)) # gaussian kernel with sigma = 1
    # sigma is adjusted by the convolution
    tao = torch.arange(-2.58,2.58,2.58/100) # so that cdf between that range is 1% 


    # \int_{-2.58}^{2.58} f(x-t*tao)k(tao)dx
    x = x.unsqueeze(1)
    x = x.repeat([1,tao.size()[0]])
    return torch.trapezoid(f(x-t*tao)*k(tao),tao)
def F_grad(x:torch.Tensor,t): 
    k_grad = lambda _x : torch.exp(-(_x*_x)/2)/(sqrt(2*pi))*(-_x/t) # gaussian kernel with sigma = 1
    # sigma is adjusted by the convolution
    tao = torch.arange(-2.58,2.58,2.58/100) # so that cdf between that range is 1% 


    # \int_{-2.58}^{2.58} f(x-t*tao)k(tao)dx
    x = x.unsqueeze(1)
    x = x.repeat([1,tao.size()[0]])
    return torch.trapezoid(f(x-t*tao)*k_grad(tao),tao)




############### find initial stationary point ###############
T = 300 #steps of optimization
x_init = 5
lr = 0.0075


# control method
x_control = torch.tensor([x_init])
for t in range(T):
    x_new = x_control[-1:] - lr*f_grad(x_control[-1:])
    x_control = torch.cat([x_control,x_new])

# gauss homotopy method
x_gauss = torch.tensor([x_init])
s_gauss = [2,0.001]

for t in range(T):
    match t :
        case 0: s = s_gauss[0]
        case 150:  s = s_gauss[1]
            
    x_new = x_gauss[-1:] - lr*F_grad(x_gauss[-1:],s)
    x_gauss = torch.cat([x_gauss,x_new])
# x_gauss = torch.tensor([x_init])


############### visualization ###############
fig = plt.figure(dpi = (dpi:=100),figsize=[1000/dpi,800/dpi])

# show the function
x_all = torch.arange(-10,10,20/2000)
sigma = [0.1,0.5,2]

plt.subplot(2,2,1)
plt.title('function comparison')
plt.plot(x_all,f(x_all),color=(0,0,0),label='objective function')
for t in sigma:
    plt.plot(x_all,F(x_all,t),color=(0,0.5+(-log(t)/log(10)/4),0),label=f'sigma = {t}')
plt.legend()

plt.subplot(2,2,3)
plt.title('derivative comparison')
plt.plot(x_all,f_grad(x_all),color=(0,0,0),label='objective function')
for t in sigma:
    plt.plot(x_all,F_grad(x_all,t),color=(0,0.5+(-log(t)/log(10)/4),0),label=f'sigma = {t}')
plt.legend()

# == optimization comparison
optimization_ax = plt.subplot(1,2,2)
plt.plot(x_all,f(x_all),color=(0,0,0)) #the objective function

optimization_title = plt.title(f'control i={0}')
gauss_scatter = plt.scatter([],[],c=arange(0),cmap='Reds_r',label='gauss')
control_scatter = plt.scatter([],[],c=arange(0),cmap='Blues_r',label='control')
leg = plt.legend()
leg.legend_handles[0].set_array(None)
leg.legend_handles[0].set_facecolor((1,0,0))
leg.legend_handles[1].set_array(None)
leg.legend_handles[1].set_facecolor((0,0,1))

def update(i):
    optimization_ax.set_title(f'control i={i}/{T}')

    control_data = torch.stack([x_control[:i],f(x_control[:i])],dim=1).numpy()
    control_scatter.set_offsets(control_data)
    gauss_data = torch.stack([x_gauss[:i],f(x_gauss[:i])],dim=1).numpy()
    gauss_scatter.set_offsets(gauss_data)

    
    optimization_value = torch.sqrt( torch.arange(0,i).flip(0))
    control_scatter.set_array(optimization_value.numpy())
    control_scatter.set_clim(0,
        torch.amax(optimization_value).item() if optimization_value.size()[0] != 0 else 0)
    gauss_scatter.set_array(optimization_value.numpy())
    gauss_scatter.set_clim(0,
        torch.amax(optimization_value).item() if optimization_value.size()[0] != 0 else 0)

# for i in range(T):
#     update(i)
#     plt.pause(0.05)
# plt.show()

anim = FuncAnimation(fig,update,T,interval=50)
anim.save('result.gif','pillow')







 
