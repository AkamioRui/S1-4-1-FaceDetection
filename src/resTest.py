from concurrent.futures import thread
from csv import Error

from sympy import Line
import torch
torch.set_default_device(torch.accelerator.current_accelerator())
torch.set_default_dtype(torch.float64)

from matplotlib import pyplot as plt
# create a model
# w = he-init
# bias normal(0,var = 1E-6)
# data = MNIST
# opt = adam 1E-3
# acc = 95%-98%
    # try histing the model acouple time to see weight?
    

 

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
    # def __new__(cls,WnB):
    #     obj = torch.as_tensor(WnB)
    #     assert obj.shape == (3,), f"{obj.shape=} should be (3,)"    
    #     return obj.as_subclass(cls)
    def __init__(self,WnB):
        self.linear = torch.as_tensor(WnB)
        assert self.linear.shape == (3,), f"{self.linear.shape=} should be (3,)"    
    def __call__(self,x:torch.Tensor):
        r"""
        tensor representing ax+by-c as [a,b,c]
        Args:
            x(tensor(...,2)): sets of 2D point.
        
        Returns:
            out(tensor(...,1)):  = (...,0)*a + (...,1)*b - c.
        """
        assert x.shape[-1] == 2, f"{x.shape=} should be (...,2)"
        return (x @ self.linear[0:2] - self.linear[2])
    def __repr__(self):
        return f"{self.linear[0]}*x + {self.linear[1]}*y - {self.linear[2]}"
# print("bad")
# a = Linear_ReLU_2([-1,4,6,3])
# print("good")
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
    def __init__(self,region):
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
    def plot(self):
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
        plt.plot(
            points[:,0].to(device="cpu"),
            points[:,1].to(device="cpu"),
            '-o'
        )
    def showPlot(self):
        plt.figure()
        self.plot()
        plt.show()

    ############### actuall move ###############
    def __truediv__(self,linear:Linear_ReLU_2)->list["Region_2"]:
        # TODO generalize to any piecewise linear
        """
        devide the region into 2: region with linear(x)>=0 and linear(x)<=0
        if ... 
        """
        if isinstance(linear,Linear_ReLU_2):

            # bacause it's ReLU
            threshold = [0]

            
            subregion = [[] for _ in range(len(threshold)+1)]
            # this is a `domain index`, 
            # for visualization: domain idx for 3 domain -> [0],-1,[1],-2,[2]
            # so idx=0 is for x < threshold[0]
            # so idx=-1 is for x == threshold[0]
            prev_idx = None 
            prev_vertex = None 
            for vertex in self.region:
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
                if domain_idx == None: raise Error(f"{value=} doesnt fall on any threshold")

                

                def append_atEdgeVertex(vertex,domain_idx):
                    subregion[-domain_idx-1].append(vertex)
                    subregion[-domain_idx].append(vertex) 
                def append_inDomainVertex(vertex,domain_idx):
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
                                       
                        append_atEdgeVertex(prev_vertex*(t) + vertex*(1-t),-edge_idx)

                # handle current vertex
                if domain_idx <0: append_atEdgeVertex(vertex,domain_idx) 
                else: append_inDomainVertex(vertex,domain_idx)
                # next rotation
                prev_idx = domain_idx
                prev_vertex = vertex

            return [Region_2(torch.cat(x)) for x in subregion]
            
            
        else: raise TypeError(f"{Region_2.__name__} instance is devided by {Linear_ReLU_2.__name__}, instead divisor is {type(linear)}")
# print("bad data:")
# a = Region_2([[0.,0.],[1.,0.],[0.1,0.1],[0.,1.]])
# print("good data:")
# a = Region_2([[0.,0.],[1.,0.],[0.,1.]])
# a.showPlot()
# print("split region:")
a = Region_2([[0.,0.],[1.,0.],[0.,1.]])
l = Linear_ReLU_2([1.,-1.,0])
b1,b2 = a/l
plt.figure()
b1.plot()
b2.plot()
plt.show()
# TODO make plot() fill area
# a.showPlot()


    

# class LinearRegion_2(Region_2,Linear_ReLU_2):
#     """
#     vertex:Region_2, the region vertex
#     linearF:torch.Tensor[1,3], [a,b,c] interpreted as a*x+b*y-c
#     """
#     def __init__(self,region:torch.Tensor|Region_2,linearF:torch.Tensor):
#         if isinstance(region,Region_2):
#             self.region = region
#         else : 
#             super().__init__(region)
        
#         assert linearF.size() == (3,), f"{linearF.size()=}; should be (3)"
#         self.linearF = linearF
#     def __repr__(self):
#         return super().__repr__()+f"\n  F = {self.linearF[0]:f}x {self.linearF[1]:+f}y {self.linearF[2]:+f}"
#     def plot(self):
#         super().plot()

#         self.region[:,0].sum()
#         plt.text(
            
#         )
# print("good data1:")
# r1 = Region_2([torch.tensor([0,0]),torch.tensor([1,0]),torch.tensor([0,1])])
# LinearRegion_2(r1,torch.tensor([1,2,3]))
# print("good data2:")
# k1 = LinearRegion_2([torch.tensor([0,0]),torch.tensor([1,0]),torch.tensor([0,1])],torch.tensor([1,2,3]))
# print(f"{k1=}")




# merge of Map2DNeuron into 1 map, split overlaping region into seperate region, and store linearF from each neuron

def get_map_2D(model:torch.nn.Module):
    """
        input: 
        - torch.nn
        
        output: 
        - LinearRegion_2[] for each node
    """
    # generate u and v
    # get bound of x and y from u*x + v*y
    # generate raw(unmerged) region for each node
    # merge each region


    pass


# average Dist
    # for 15 initial w and b
        # done at init, and after 
            # for 10000 points n(mean,var from MNIST)
