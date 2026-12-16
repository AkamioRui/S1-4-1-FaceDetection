import sys
from typing import Sequence

from matplotlib import pyplot as plt

import torch
import torchvision

torch.set_default_device(torch.accelerator.current_accelerator())
torch.set_default_dtype(torch.float64)
class ResNet(torch.nn.Module):
    """
    input -> preceptron + ReLU --> preceptron + ReLU --(+ its input)--> ... 
    Args:
        channel(list[int]): each channel must be the same size
    
    weight = he-init
    bias = normal(0,var = 1E-6)
    opt = adam (lr=1E-3)
    """
    def __init__(self, channel:list[int]):
        super().__init__()

        # create submodule
        in_feature = 784 #from MNIST
        out_feature = 10 #from MNIST
        in_out = zip([in_feature,*channel],[*channel,out_feature])
        self.linear = torch.nn.ModuleList(
            [torch.nn.Sequential(torch.nn.Linear(i,o),torch.nn.ReLU()) for i,o in in_out]
        ) 
        

        # he_init
        def he_init(m):
            if isinstance(m,torch.nn.Linear):
                torch.nn.init.kaiming_normal_(m.weight,mode="fan_in",nonlinearity="relu")
                torch.nn.init.normal_(m.bias,mean=0,std=1E-12)
        self.apply(he_init)

        # optimizer
        self.optimizer = torch.optim.Adam(self.parameters(),lr=1E-3)
                
    def __call__(self,input:torch.Tensor):
        result = input
        
        result = self.linear[0](result)
        for linear in self.linear[1:-1]:
            result = linear(result) + result
        result = self.linear[-1](result)
        return result
        # TODO test __call__
    def train(self):
        self.optimizer.zero_grad()

        # data = MNIST
        # acc = 95%-98%
        # TODO define train 
        pass
        
############### test ###############
model = ResNet([20,20,20])

# # __init__ makesure the linear and 
# plt.figure(layout='constrained')
# for (name,p),i in zip(model.named_parameters(),range(9)):
#     plt.subplot(4,4,i+1)
#     plt.title(name)
#     plt.hist(p.flatten().detach().to(device='cpu'))
# plt.show()

tf = torchvision.transforms.Compose( [
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Lambda(lambda i: i.flatten()),
])
mnist_train = torchvision.datasets.MNIST('myDataset',train=True,download=True,transform=tf)
# mnist_eval = torchvision.datasets.MNIST('myDataset',train=False,download=True,transform=tf)

# __call__
batch = torch.utils.data.DataLoader(mnist_train,1).__iter__().__next__()
# TODO how do you test if the model is processing the data correctly?


sys.exit()
############### get dataset ###############




# # # test
# img,train = mnist_train[0]
# print(f"{(img,train)=}")
# plt.figure()
# plt.imshow(img) # comment out the content of transform first
# plt.show()







    

 

# 1D test
    # for each different hyperparameter model
        # for 5 initial w and b
            # for 100 line in a set
# analyze layer by layer, each create a function: [range1]at+b, [range2]ct+d,


# 2D test
    # for each different hyperparameter model
        # for each initial w and b
            # for each pair of perpendicular line in a set



class Linear_ReLU_2:
    """
    tensor representing ax+by-c as [a,b,c]
    Args:
        WnB(tensor(3,)):
    """
    ############### formality (creation and visual) ###############
    def __init__(self,WnB:Sequence[float]|torch.Tensor|"Linear_ReLU_2"):
        # clone
        if isinstance(WnB,Linear_ReLU_2): 
            self.linear = WnB.linear.clone().detach()
            return
        # actual init
        if isinstance(WnB,torch.Tensor): 
            self.linear = WnB.clone()
        else: 
            self.linear = torch.tensor(WnB)
        assert self.linear.shape == (3,), f"{self.linear.shape=} should be (3,)"    
    def __call__(self,x:torch.Tensor):
        r"""
        tensor representing ax+by-c as [a,b,c]
        Args:
            x(tensor(...,2)): sets of 2D point.
        
        Returns:
            out(tensor(...,1)):  = (...,0)*a + (...,1)*b - c.
        """
        x = torch.nn.functional.pad(x,(0,1),value=-1.)
        return x @ self.linear
    def __repr__(self):
        return f"[{self.linear[0]:+.2g}*x  {self.linear[1]:+.2g}*y  {-self.linear[2]:+.2g}]"
# a = Linear_ReLU_2([-1,4,6,3])
# # self.linear.shape=torch.Size([4]) should be (3,)

# a = Linear_ReLU_2([-1.,4.,6.])
# b = a(torch.tensor([[2.,3.],[1.,2.]]))
# print(f"{b=}") #tensor([4., 1.], device='cuda:0')

class Region_2:
    """
    ordered list of vertices forming a convex region.
    (vertice i connects to i+1)

    input:
    - an iterable that as_tensor can convert into tensor. dimension should be (>3,2)
    """
    ############### formality (creation and visual) ###############
    def __init__(self,region:Sequence[Sequence[float]]|torch.Tensor|"Region_2"):
        # clone
        if isinstance(region,Region_2): 
            self.region = region.region.clone().detach()
            return
        # init
        if isinstance(region,torch.Tensor): 
            self.region = region.clone()
        else: 
            self.region = torch.tensor(region)
        
        assert self.region.shape[0] >= 3, f"{self.region.shape=} should be (>3,2)"
        assert self.region.shape[1] == 2, f"{self.region.shape=} should be (>3,2)"
        assert Region_2.isConvex(self.region), "list of vertex is not convex"

    @staticmethod
    def isConvex(region:torch.Tensor):
        cur_dir = (region[1,:]-region[0,:]).squeeze()
        angle = 0
        for i in range(len(region)):
            next_dir = (
                region[(i+2)%len(region),:]
                -region[(i+1)%len(region),:]
            ).squeeze()
            new_angle = (cur_dir[0]*next_dir[1] - cur_dir[1]*next_dir[0]).item()
            if angle == 0: angle = new_angle
            elif angle*new_angle<0:
                return False
            cur_dir = next_dir
        return True
    
    def __repr__(self):
        return f"R = {','.join([x.tolist().__repr__() for x in self.region])}"
    def plot(self,**kwargs):
        """
        call showPlot instead 
        
        this is a protected function, used for defining plot for children.
        """
        # # move the points a bit closer so that overlapping lines are visible.
        # region = self.region
        # center = region.sum(0,keepdim=True)/float(region.shape[0])
        # shift = center - region 
        # shift = shift/ (shift *shift ).sum(1,keepdim=True) * 0.1
        # points = region + shift
        # points = torch.cat([points[:,:],points[0:1,:]]) 

        points = torch.cat([self.region[:,:],self.region[0:1,:]]) 
        plt.fill(
            points[:,0].to(device="cpu"),
            points[:,1].to(device="cpu"),
            alpha = 0.3
        )
        plt.plot(
            points[:,0].to(device="cpu"),
            points[:,1].to(device="cpu"),
            '-o',
            **kwargs
        )
    def showPlot(self):
        plt.figure()
        self.plot()
        plt.show()

    ############### actuall move ###############
    def __truediv__(self,linear:Linear_ReLU_2)->list["Region_2"]:
        """
        devide the region into 2: region with linear(x)>=0 and linear(x)<=0
        for general piecewise: manually change the threshold prameter inside this function
        """
        if isinstance(linear,Linear_ReLU_2):

            # bacause it's ReLU
            # threshold = [-0.1,0.2] fail
            threshold = [0] 
            

            
            subregion = [[] for _ in range(len(threshold)+1)]
            # this is a `domain index`, 
            # for visualization: domain idx for 3 domain -> [0],-1,[1],-2,[2]
            # so idx=0 is for x < threshold[0]
            # so idx=-1 is for x == threshold[0]
            prev_idx = None 
            prev_vertex = None 
            for vertex in torch.cat([self.region[:,:],self.region[0:1,:]]):
                vertex = vertex.unsqueeze(0)
               
                # get domain index
                value = linear(vertex).item()
                domain_idx = None
                if value > threshold[-1] : domain_idx = len(threshold)
                else:
                    for t in range(len(threshold)):
                        if value < threshold[t]: 
                            domain_idx = t
                            break
                if domain_idx == None:
                    for t in range(len(threshold)):
                        if value == threshold[t]: domain_idx = -(t+1)
                if domain_idx == None: raise ValueError(f"{value=} doesnt fall on any threshold")

                

                # print(f"{vertex};{domain_idx=}")
                def append_atEdgeVertex(vertex,domain_idx):
                    # print(f"-append edge {vertex};{domain_idx-1=}")
                    # print(f"-append edge {vertex};{domain_idx=}")
                    subregion[-domain_idx-1].append(vertex)
                    subregion[-domain_idx].append(vertex) 
                def append_inDomainVertex(vertex,domain_idx):
                    # print(f"-append domain {vertex};{domain_idx=}")
                    subregion[domain_idx].append(vertex)
                
                # (only after second iteration) handle skipped edge vertex 
                if prev_idx != None and prev_vertex != None: 
                    # find the starting and ending index
                    # for visualization: domain idx for 3 domain -> [0],-1,[1],-2,[2]
                    if abs(prev_idx)-(0.5 if prev_idx<0 else 0) < abs(domain_idx)-(0.5 if domain_idx<0 else 0):
                        start_idx = prev_idx
                        end_idx = domain_idx
                        prev_is_smaller = True
                    else: 
                        start_idx = domain_idx
                        end_idx = prev_idx
                        prev_is_smaller = False
                    # convert idx into domain index for edge (idx<0) they need to cover 
                    start_idx = -abs(start_idx)-1 # inclusive
                    end_idx = -end_idx-1 if end_idx>0 else end_idx # exclusive


                    
                    # create & append vertex for each index
                    # must be done from the closest to prev_vertex
                    for edge_idx in range(start_idx,end_idx,-1)[::1 if prev_is_smaller else -1]:
                        # find (a b)*(prev_vertex*(t) + vertex*(1-t)) -c = threshold
                        t = (threshold[-edge_idx-1]-linear(vertex))/(linear(prev_vertex-vertex)+linear.linear[2])
                        assert 0<=t and t<=1, f"{t=}"
                        append_atEdgeVertex(prev_vertex*(t) + vertex*(1-t),edge_idx)
                                       

                # handle current vertex
                if domain_idx <0: append_atEdgeVertex(vertex,domain_idx) 
                else: append_inDomainVertex(vertex,domain_idx)
                
                # next rotation
                prev_idx = domain_idx
                prev_vertex = vertex
                # print("\n".join([x.__repr__() for x in subregion]))
                # print("\n\n")

            
            return [Region_2(torch.cat(x)) for x in subregion]
            
            
        else: raise TypeError(f"{Region_2.__name__} instance is devided by {Linear_ReLU_2.__name__}, instead divisor is {type(linear)}")
# print("bad data:")
# a = Region_2([[0.,0.],[1.,0.],[0.1,0.1],[0.,1.]])
# print("good data:")
# a = Region_2([[0.,0.],[1.,0.],[0.,1.]])
# a.showPlot()
# print("split region:")
# a = Region_2([[0.,0.],[1.,0.],[0.,1.]])
# l = Linear_ReLU_2([1.,-1.,0])
# b1,b2,b3 = a/l
# plt.figure()
# b1.plot(label = "0")
# b2.plot(label = "1")
# b3.plot(label = "2")
# plt.legend()
# plt.show()



    

class LinearRegion_ReLU_2(Region_2,Linear_ReLU_2):
    """
    vertex:Region_2, the region vertex
    linearF:torch.Tensor[1,3], [a,b,c] interpreted as a*x+b*y-c
    """
    ############### formality (creation and visual) ###############
    def __init__(
            self,
            region:Sequence[Sequence[float]]|torch.Tensor|Region_2,
            linear:Sequence[float]|torch.Tensor|Linear_ReLU_2
        ):
        Region_2.__init__(self,region)
        Linear_ReLU_2.__init__(self,linear)
        
    def __repr__(self):
        return f"{{{Linear_ReLU_2.__repr__(self)}}}{Region_2.__repr__(self)}"
    def plot(self,*,showLinear:bool=True,**kwargs):
        Region_2.plot(self,**kwargs)

        if showLinear:
            x,y = self.region[:,:].sum(dim=0)/self.region.shape[0]
            plt.annotate(
                Linear_ReLU_2.__repr__(self), 
                xytext=(x.item(),y.item()), 
                xy=tuple(torch.nn.functional.normalize(self.linear[0:2]).tolist()),
                arrowprops=dict(arrowstyle="->")
            )
            # plt.text(x.item(),y.item(),Linear_ReLU_2.__repr__(self))

    # def showPlot(self): use inherited 
        

    ############### actuall move ###############
    def __truediv__(self,linear:Linear_ReLU_2)->list["LinearRegion_ReLU_2"]:
        subregion = Region_2.__truediv__(self,linear)
        return [
            LinearRegion_ReLU_2(subregion[0],self.linear*0),
            LinearRegion_ReLU_2(subregion[1],self.linear),
            ]
############### test ###############
# a = LinearRegion_ReLU_2([[0.,0.],[1.,0.],[0.1,0.1],[0.,1.]],[1,1,2]) 
# # list of vertex is not convex

# a = LinearRegion_ReLU_2([[0.,0.],[1.,0.],[0.,1.]],[1,1,2,0])
# # self.linear.shape=torch.Size([4]) should be (3,)

# a = LinearRegion_ReLU_2([[0.,0.],[1.,0.],[0.,1.]],[1,1,2])
# a.showPlot()

# l = Linear_ReLU_2([1.,-1.,0.3])
# b = a/l
# plt.figure()
# [b[i].plot(label = f"r{i}") for i in range(len(b))]
# plt.legend()
# plt.show()




# merge of Map2DNeuron into 1 map, split overlaping region into seperate region, and store linearF from each neuron

def get_map_2D(model:ResNet):
    """
        input: 
        - torch.nn
        
        output: 
        - LinearRegion_2[] for each node
    """
    ############### generate u and v ###############
    in_dim = model.linear[0]
    # FIXME how do I open a nn.seqeuntial[0]
    # TODO set model node
    torch.nn.functional.normalize(torch.zeros(2,in_dim))

    ############### get bound of x and y from u*x + v*y ###############
    # generate raw(unmerged) region for each node
    # merge each region


    pass


# average Dist
    # for 15 initial w and b
        # done at init, and after 
            # for 10000 points n(mean,var from MNIST)
