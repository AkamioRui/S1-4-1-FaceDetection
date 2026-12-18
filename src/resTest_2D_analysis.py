from csv import Error
from math import inf, isinf
import sys
from typing import Sequence

from matplotlib import pyplot as plt

from sympy import EX, Domain
import torch
import torchvision
import tqdm
from resTest_model import ResNet


# 2D test
    # for each different hyperparameter model
        # for each initial w and b
            # for each pair of perpendicular line in a set



class HyperLinear_2D:
    """
    tensor(N,3) representing a series of ax+by-c as [[a,b,c],...] 
    Args:
        WnB: N is arbitrary number
    """
    ############### formality (creation and visual) ###############
    def __init__(self,WnB:Sequence[Sequence[float]]|torch.Tensor|"HyperLinear_2D"):
        # clone
        if isinstance(WnB,HyperLinear_2D): 
            self.linear = WnB.linear.clone().detach()
            return
        # actual init
        if isinstance(WnB,torch.Tensor): 
            self.linear = WnB.clone()
        else: 
            self.linear = torch.tensor(WnB)
        assert self.linear.shape.__len__() == 2, f"{self.linear.shape=} should be (N,3)"    
        assert self.linear.shape[1] == 3, f"{self.linear.shape=} should be (N,3)"    
    def __call__(self,x:torch.Tensor):
        r"""
        tensor(N,3) representing a series of ax+by-c as [[a,b,c],...] 
        Args:
            x(tensor(...,2)): sets of 2D point.
        
        Returns:
            out(tensor(...,N)):  = (...,0)*a + (...,1)*b - c.
        """
        x = torch.nn.functional.pad(x,(0,1),value=-1.)
        return x @ self.linear.permute(1,0)
    def __repr__(self):
        body = "\n".join([f"[{w[0]:.2g}*x  {w[1]:+.2g}*y  {-w[2]:+.2g}]" for w in self.linear])
        return "[\n"+body+"\n]"
# a = HyperLinear_2D([[-1,4,6,3]])
# # self.linear.shape=torch.Size([1, 4]) should be (N,3)

# a = HyperLinear_2D([[-1.,4.,6.],[0,0,1],[1,0,100]])
# print(a)
# b = a(torch.tensor([[2.,3.],[1.,2.]]))
# print(f"{b=}") #tensor([4., 1.], device='cuda:0')
# # [[  4.,  -1., -98.],
# # [  1.,  -1., -99.]]

class Linear_2D:
    """
    tensor representing ax+by-c as [a,b,c]
    Args:
        WnB(tensor(3,)):
    """
    ############### formality (creation and visual) ###############
    def __init__(self,WnB:Sequence[float]|torch.Tensor|"Linear_2D"):
        # clone
        if isinstance(WnB,Linear_2D): 
            self.linear = WnB.linear.clone().detach()
            return
        # actual init
        if isinstance(WnB,torch.Tensor): 
            self.linear = WnB.clone()
        elif isinstance(WnB,Sequence): 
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
        return f"[{self.linear[0]:.2g}*x  {self.linear[1]:+.2g}*y  {-self.linear[2]:+.2g}]"
# a = Linear_2D([-1,4,6,3])
# # self.linear.shape=torch.Size([4]) should be (3,)

# a = Linear_2D([-1.,4.,6.])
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
    def __truediv__(self,linear:Linear_2D)->list["Region_2|None"]:
        """
        devide the region into 2: region with linear(x)>=0 and linear(x)<=0
        for general piecewise: manually change the threshold prameter inside this function
        """
        # bacause it's ReLU
        # threshold = [-0.1,0.2] fail
        threshold = [0] 
        try:
            
            subregion:list[list[torch.Tensor]] = [[] for _ in range(len(threshold)+1)]

            
            def getDomainIdx(vertex:torch.Tensor):
                """
                returns a `domain index`,  
                for visualization: domain idx for 3 domain -> [0],-1,[1],-2,[2]  
                so idx=0 is for x < threshold[0]  
                so idx=-1 is for x == threshold[0]  
                """
                # should be implemented in Linear_2;  getDomainIdx(points,piecewise)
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
                return domain_idx

            prev_vertex = self.region[0,:]
            prev_idx =  getDomainIdx(self.region[0,:])
            for vertex in torch.cat([self.region[1:,:],self.region[0:1,:]]):
                vertex = vertex.unsqueeze(0)
                domain_idx = getDomainIdx(vertex)

                # print(f"{vertex};{domain_idx=}")
                def append_atEdgeVertex(vertex:torch.Tensor,domain_idx):
                    # print(f"-append edge {vertex};{domain_idx-1=}")
                    # print(f"-append edge {vertex};{domain_idx=}")
                    subregion[-domain_idx-1].append(vertex)
                    subregion[-domain_idx].append(vertex) 
                def append_inDomainVertex(vertex,domain_idx):
                    # print(f"-append domain {vertex};{domain_idx=}")
                    subregion[domain_idx].append(vertex)
                
                # handle skipped edge vertex 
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
                _={
                    "linear(vertex)":linear(vertex),
                    "linear(prev_vertex-vertex)+linear.linear[2]":linear(prev_vertex-vertex)+linear.linear[2]
                }    
                for edge_idx in range(start_idx,end_idx,-1)[::1 if prev_is_smaller else -1]:
                    # find (a b)*(prev_vertex*(t) + vertex*(1-t)) -c = threshold
                    t = (threshold[-edge_idx-1]-_["linear(vertex)"])/_["linear(prev_vertex-vertex)+linear.linear[2]"]
                    if isinf(t): continue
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

            result = []
            for x in subregion:
                if len(x)==0:
                    result.append(None)
                    continue
                # for when linear line only hits an edge or a vertex
                value = linear(torch.stack(x,0))
                isnotEmpty = ((value <0)  | (value >0)).any()
                if not isnotEmpty: 
                    result.append(None)
                    continue
                result.append(Region_2(torch.cat(x)))
                     
            return result
        except Exception as e:
            e.add_note(f"division on {self.region}\nby{linear}")
            raise
  
# print("bad data:")
# a = Region_2([[0.,0.],[1.,0.],[0.1,0.1],[0.,1.]])
# print("good data:")
# a = Region_2([[0.,0.],[1.,0.],[0.,1.]])
# a.showPlot()
print("split region:")
a = Region_2([[0.,0.],[1.,0.],[0.,1.]])
l = Linear_2D([1.,-1.,0])
b = a/l
plt.figure()
[_b.plot(label = f"{i}")  for _b,i in zip(b,range(9))] #type:ignore
plt.legend()
plt.show()
sys.exit()



    
# may be redundant, just use tuple(region,linear) 
class LinearRegion_ReLU_2(Region_2,Linear_2D):
    """
    vertex:Region_2, the region vertex
    linearF:torch.Tensor[1,3], [a,b,c] interpreted as a*x+b*y-c
    """
    ############### formality (creation and visual) ###############
    def __init__(
            self,
            region:Sequence[Sequence[float]]|torch.Tensor|Region_2,
            linear:Sequence[float]|torch.Tensor|Linear_2D
        ):
        Region_2.__init__(self,region)
        Linear_2D.__init__(self,linear)
        
    def __repr__(self):
        return f"{{{Linear_2D.__repr__(self)}}}{Region_2.__repr__(self)}"
    def plot(self,*,showLinear:bool=True,**kwargs):
        Region_2.plot(self,**kwargs)

        if showLinear:
            x,y = self.region[:,:].sum(dim=0)/self.region.shape[0]
            plt.annotate(
                Linear_2D.__repr__(self), 
                xytext=(x.item(),y.item()), 
                xy=tuple(torch.nn.functional.normalize(self.linear[0:2]).tolist()),
                arrowprops=dict(arrowstyle="->")
            )
            # plt.text(x.item(),y.item(),Linear_2D.__repr__(self))

    # def showPlot(self): use inherited 
        

    ############### actuall move ###############
    def __truediv__(self,linear:Linear_2D)->list["LinearRegion_ReLU_2|None"]:
        subregion = Region_2.__truediv__(self,linear)

        return [
            LinearRegion_ReLU_2(subregion[0],self.linear*0) if subregion[0] != None else None,
            LinearRegion_ReLU_2(subregion[1],self.linear)   if subregion[1] != None else None,
            ]
############### test ###############
# a = LinearRegion_ReLU_2([[0.,0.],[1.,0.],[0.1,0.1],[0.,1.]],[1,1,2]) 
# # list of vertex is not convex

# a = LinearRegion_ReLU_2([[0.,0.],[1.,0.],[0.,1.]],[1,1,2,0])
# # self.linear.shape=torch.Size([4]) should be (3,)

# a = LinearRegion_ReLU_2([[0.,0.],[1.,0.],[0.,1.]],[1,1,2])
# a.showPlot()

# l = Linear_2D([1.,-1.,0.3])
# b = a/l
# plt.figure()
# [b[i].plot(label = f"r{i}") for i in range(len(b))]
# plt.legend()
# plt.show()




def get_InitialRegion_2D(in_dim:int)->tuple[Region_2,HyperLinear_2D]:
    """
    creates 2 perpendicular in_dim vector u and v .  
    return the region of x and y such that ux+vy+0.5 is in [0,1]^in_dim.  
    also return u and v as ux+vy+0.5
    """

    u,v = torch.nn.init.normal_(torch.zeros(2,in_dim))
    v = v - u * (v@u)/(u@u)
    u = torch.nn.functional.normalize(u,dim=0)
    v = torch.nn.functional.normalize(v,dim=0)
    hyperlinear = HyperLinear_2D(torch.stack([u,v,torch.zeros(in_dim)],1))


    # create initial region bounded by 2 dimention
    vertexes = None #type:ignore
    for i in range(in_dim):
        for j in range(i+1,in_dim):
            if u[i]/v[i] != u[j]/v[j]:
                # ux+vy+0.5  at ith and jth. find vertexes for (0,0),(0,1),(1,1),(1,0)
                vertexes:torch.Tensor = torch.linalg.solve(
                    torch.tensor([
                        [u[i], v[i]],
                        [u[j], v[j]]
                        ]),
                    torch.tensor([
                        [0.5,0.5,-0.5,-0.5],
                        [0.5,-0.5,-0.5,0.5]
                        ]),
                    )
                break
    if vertexes == None: raise ValueError(f"(impossible){u=};{v=};all pair are parallel")
    region = Region_2(vertexes.permute(1,0))

    # generating applying other constraint
    
    for k in range(in_dim):
        if region == None: raise ValueError("(impossible) region turns out to be 0")
        region,_ = region/Linear_2D([u[k].item(),v[k].item(),0.5])
        if region == None: raise ValueError("(impossible) region turns out to be 0")
        _,region = region/Linear_2D([u[k].item(),v[k].item(),-0.5])
        if region == None: raise ValueError("(impossible) region turns out to be 0")
        
    return (region,hyperlinear)

def get_LinearRegion_2D(model:ResNet)->list[list[list[tuple[Region_2,Linear_2D]]]]:
    """
    Returns:
        list(list(layer_idx,output_idx)): each entry is list of (the region, and its linear function)
    """
    # init
    result:list[list[list[tuple[Region_2,Linear_2D]]]] = []
    for module in model.linear.modules():
        if isinstance(module,torch.nn.Linear):
            result.append([[] for _ in range(module.out_features)])

    # main process
    previous_hyperlayer = [(get_InitialRegion_2D(3))]
    print(previous_hyperlayer)
    # previous_hyperlayer = [(get_InitialRegion_2D(784))]
    
    # for layer in result:
    #     for nodes in layer:
    #         for region,
            


    return result


    
def prune_LinearRegion():
    """
    merge neighboring LinearRegion that 
    """
    pass

if __name__ == "__main__":
    # for x in tqdm.tqdm(range(100)):
    get_LinearRegion_2D(ResNet([3,3,3]))
    
    
        

