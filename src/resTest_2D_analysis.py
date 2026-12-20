from datetime import datetime
from math import inf, isinf
import os
from pathlib import Path
import sys
from typing import Any, NamedTuple, Sequence, TypedDict

from matplotlib import pyplot as plt


from matplotlib.colors import ListedColormap
from matplotlib.font_manager import X11FontDirectories
import torch
import torchvision
import tqdm
from resTest_model import ResNet



import warnings
warnings.filterwarnings("error", message=".*requires_grad=True to a scalar.*")
    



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
    def plot(self,boundary:"Region_2D",*,alwaysShow:bool=False,**kwargs):
        if self.linear[0] == 0 and  self.linear[1] == 0 :
            plt.plot([],**kwargs)
        x,y = boundary.intersection(self,isForPlot=True)
        if alwaysShow and len(x) < 2:
            l = Linear_2D([self.linear[1].item(),-self.linear[0].item(),0])
            v = l(boundary.region)
            _,p1_idx = v.max(0)
            _,p2_idx = v.min(0)


            linear = self.linear.detach()
            p1 = boundary.region[p1_idx,:].detach()
            p1 = p1-(self(p1).item())*linear[:2]/(linear[:2]@linear[:2])
            p1 = p1.tolist()
            
            p2 = boundary.region[p2_idx,:].detach()
            p2 = p2-(self(p2).item())*linear[:2]/(linear[:2]@linear[:2])
            p2 = p2.tolist()
            x,y = (p1[0],p2[0]),(p1[1],p2[1])
            
        plt.plot(x,y,**kwargs)
    def __repr__(self):
        return f"[{self.linear[0]:.2g}*x  {self.linear[1]:+.2g}*y  {-self.linear[2]:+.2g}]"
    ############### mechanics ###############
    def __add__(self, other:"Linear_2D|Any"):
        if not isinstance(other,Linear_2D):
            other = Linear_2D(other)
        return Linear_2D(other.linear + self.linear)
# a = Linear_2D([-1,4,6,3])
# # self.linear.shape=torch.Size([4]) should be (3,)

# a = Linear_2D([-1.,4.,6.])
# b = a(torch.tensor([[2.,3.],[1.,2.]]))
# print(f"{b=}") #tensor([4., 1.], device='cuda:0')

class Region_2D:
    """
    tensor(>3,2) forming a convex region.
    (vertice i connects to i+1)

    input:
    - an iterable that as_tensor can convert into tensor. dimension should be (>3,2)
    """
    ############### formality (creation and visual) ###############
    def __init__(self,region:Sequence[Sequence[float]]|torch.Tensor|"Region_2D"):
        # clone
        if isinstance(region,Region_2D): 
            self.region = region.region.clone().detach()
            return
        # init
        if isinstance(region,torch.Tensor): 
            self.region = region.clone()
        else: 
            self.region = torch.tensor(region)
        
        assert self.region.shape[0] >= 3, f"{self.region.shape=} should be (>3,2)"
        assert self.region.shape[1] == 2, f"{self.region.shape=} should be (>3,2)"
        assert Region_2D.isConvex(self.region), "list of vertex is not convex"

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

        region = self.region.detach().to(device="cpu")
        points = torch.cat([region[:,:],region[0:1,:]]) 
        plt.fill(
            points[:,0],
            points[:,1],
            alpha = 0.3
        )
        plt.plot(
            points[:,0],
            points[:,1],
            '-o',
            **kwargs
        )
    def showPlot(self):
        plt.figure()
        self.plot()
        plt.show()
    def __call__(self): #only for annotation
        """
        tensor(>3,2) forming a convex region.
            (vertice i connects to i+1)
        """
        pass
    ############### actuall move ###############
    def intersection(self,linear:Linear_2D, isForPlot:bool=False)->list[tuple[float,float]]:
        result=[]
        try:  
            prev_vertex = self.region[0,:]
            prev_domain = linear(prev_vertex)
            for cur_vertex in torch.cat([self.region[1:,:],self.region[:1,:]],0):
                cur_domain = torch.sign(linear(cur_vertex)).item()

                
                if(cur_domain == 0): # check current node
                    result.append(cur_vertex.tolist())
                elif prev_domain*cur_domain<0 : # check inbetween node for crossing
                    # find (a b)*(prev_vertex*(t) + vertex*(1-t)) -c = threshold
                    t = (-linear(cur_vertex))/(linear(prev_vertex-cur_vertex)+linear.linear[2])
                    if isinf(t): continue
                    assert 0<=t and t<=1, f"{t=}"
                    result.append((prev_vertex*(t) + cur_vertex*(1-t)).tolist())

                prev_vertex = cur_vertex
                prev_domain = cur_domain
            assert len(result)<3, f"{len(result)=},not <3"

            
            
            if isForPlot:
                x = tuple([r[0] for r in result])
                y = tuple([r[1] for r in result])
                result = [x,y]
            return result
        except Exception as e:
            e.add_note(f"division on {self.region}\nby{linear}")
            raise

    def __truediv__(self,linear:Linear_2D)->list["Region_2D|None"]:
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
                result.append(Region_2D(torch.cat(x)))
                     
            return result
        except Exception as e:
            e.add_note(f"division on {self.region}\nby{linear}")
            raise
  
# print("bad data:")
# a = Region_2D([[0.,0.],[1.,0.],[0.1,0.1],[0.,1.]])
# print("good data:")
# a = Region_2D([[0.,0.],[1.,0.],[0.,1.]])
# a.showPlot()

# print("split region:")
# a = Region_2D([[0.,0.],[1.,0.],[0.,1.]])
# l = Linear_2D([1.,-1.,0])
# b = a/l
# plt.figure()
# [_b.plot(label = f"{i}")  for _b,i in zip(b,range(9))] #type:ignore
# plt.legend()
# plt.show()
# sys.exit()

# TODO Region_2D teleport
# ## intersection
# a = Region_2D([[0.,0.],[1.,0.],[0.,1.]])
# for l in [Linear_2D([1.,-2.,0]), Linear_2D([1.,1.,0]), Linear_2D([1.,1.,-1])]:

#     plt.figure()

#     plt.subplot(1,2,1)
#     plt.grid(True)
#     [a1.plot() for a1 in a/l if a1 != None]

#     plt.subplot(1,2,2)
#     plt.grid(True)
#     a.plot()
#     l.plot(a,alwaysShow=True)

#     print(a.intersection(l))
#     plt.show()
# sys.exit()


class LinearRegion_2D(NamedTuple):
    region:Region_2D
    linear:Linear_2D
class HyperLinearRegion_2D(NamedTuple):
    region:Region_2D
    linear:HyperLinear_2D
class LinearOutput_2D(list[LinearRegion_2D]):
    pass
class HyperLinearOutput_2D(list[HyperLinearRegion_2D]):
    pass



def get_InitialRegion_2D(in_dim:int)->HyperLinearRegion_2D:
    """
    creates 2 perpendicular in_dim vector u and v .  
    return the region of x and y such that ux+vy+0.5 is in [0,1]^in_dim.  
    also return u and v as ux+vy+0.5
    """

    u,v = torch.nn.init.normal_(torch.zeros(2,in_dim))
    v = v - u * (v@u)/(u@u)
    u = torch.nn.functional.normalize(u,dim=0)
    v = torch.nn.functional.normalize(v,dim=0)
    hyperlinear = HyperLinear_2D(torch.stack([u,v,-0.5*torch.ones(in_dim)],1))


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
    region = Region_2D(vertexes.permute(1,0))

    # generating applying other constraint
    
    for k in tqdm.tqdm(range(in_dim),desc="slicing initial region"):
        if region == None: raise ValueError("(impossible) region turns out to be 0")
        region,_ = region/Linear_2D([u[k].item(),v[k].item(),0.5])
        if region == None: raise ValueError("(impossible) region turns out to be 0")
        _,region = region/Linear_2D([u[k].item(),v[k].item(),-0.5])
        if region == None: raise ValueError("(impossible) region turns out to be 0")
        
    return HyperLinearRegion_2D(region,hyperlinear)

def get_LinearRegion_2D(
        model:ResNet,
        initialHyperLinearRegion_2D:HyperLinearRegion_2D,
        *,
        seeEachCut:bool=False,
        tqdm_layer:str = "layer",
        tqdm_hyperLinearRegion:str="hyperLinearRegion"
    )->list[list[LinearOutput_2D]]:
    """
    Args:
        model(ResNet): the model to be analyzed. this is taylored to the ResNet model defined in resTest_model.py
        initialHyperLinearRegion_2D: input from get_InitialRegion_2D. Split so that get_InitialRegion_2D is reachable
        seeEachCut(bool): this will send a figure showing per layer how each region from the combined region of the previous layer is divided
        tqdm_layer(str):message for tqdm
        tqdm_hyperLinearRegion(str):message for tqdm
    Returns:
        list(list(layer_idx,output_idx)): each entry is list of (the region, and its linear function). linear function is after relu and shortcut connections(if that layer have shorcut connection)
    """
    # init
    linear_layer = [m for m in model.linear.modules() if isinstance(m,torch.nn.Linear)]
    result:list[list[LinearOutput_2D]] = []
    
    # main process
    prev_layer_output:HyperLinearOutput_2D = HyperLinearOutput_2D([initialHyperLinearRegion_2D])
    for layer,layer_idx in tqdm.tqdm(zip(linear_layer,range(len(linear_layer))),desc=tqdm_layer):
        
        result_layer:list[LinearOutput_2D] # contains the result_node for each node
        result_layer = [LinearOutput_2D() for _ in range(layer.out_features)]

        layer_output:HyperLinearOutput_2D 
        layer_output= HyperLinearOutput_2D()

        # fills in each result_node in result_layer and fill in layer_output
        for prev_layer_hyperlinear in tqdm.tqdm(prev_layer_output,desc=tqdm_hyperLinearRegion):
            layer_linear:torch.Tensor # linear function for each node BEFORE ReLU and shorcut
            layer_linear=layer.weight@prev_layer_hyperlinear.linear.linear
            layer_linear[:,2] = layer_linear[:,2]-layer.bias
            
            layer_output_fragment:HyperLinearOutput_2D
            layer_output_fragment = HyperLinearOutput_2D([
                HyperLinearRegion_2D(prev_layer_hyperlinear.region,HyperLinear_2D(torch.zeros(0,3)))
            ])

            # append to result_node in each result_layer and update layer_output_fragment
            for result_node,node_idx in zip(result_layer,range(len(result_layer))):                

                
                node_linear = Linear_2D(layer_linear[node_idx])

                # ############### piecewise function logic ###############
                # r_low,r_high = prev_layer_hyperlinear.region/node_linear
                # if layer_idx ==0 or layer_idx== len(linear_layer)-1: # doesnt have shortcut connection
                #     l_low = Linear_2D([0,0,0]) if layer_idx ==0 else node_linear
                #     l_high = node_linear
                # else: # have shortcut connection
                #     prev_layer_node_linear = Linear_2D(prev_layer_hyperlinear.linear.linear[node_idx])
                #     l_low = prev_layer_node_linear
                #     l_high = prev_layer_node_linear+node_linear

                #(test)############## piecewise function logic ###############
                if layer_idx ==0 : # ReLU, No Shortcut
                    def splitRegion(region,linear)->tuple[Region_2D|None,Region_2D|None]:
                        return region/linear
                    l_low = Linear_2D([0,0,0]) 
                    l_high = node_linear
                elif layer_idx== len(linear_layer)-1: # No ReLU, No Shortcut
                    def splitRegion(region,linear)->tuple[Region_2D|None,Region_2D|None]:
                        return region,None
                    l_low = node_linear
                    l_high = node_linear #never used,formality
                else : # ReLU, Shortcut
                    def splitRegion(region,linear)->tuple[Region_2D|None,Region_2D|None]:
                        return region/linear
                    prev_layer_node_linear = Linear_2D(prev_layer_hyperlinear.linear.linear[node_idx])
                    l_low = prev_layer_node_linear
                    l_high = prev_layer_node_linear+node_linear

                # append to result_node
                r_low,r_high = splitRegion(prev_layer_hyperlinear.region,node_linear)
                if r_high!=None: result_node.append(LinearRegion_2D(r_high,l_high))
                if r_low!=None: result_node.append(LinearRegion_2D(r_low,l_low))

                # split layer_output_fragment using this node
                layer_output_fragment_raw = [
                    (splitRegion(x.region,node_linear), x.linear.linear) 
                    for x in layer_output_fragment
                ]
                layer_output_fragment_low = [
                    HyperLinearRegion_2D(
                        x[0][0],
                        HyperLinear_2D(torch.cat([x[1],l_low.linear.unsqueeze(0)],0))
                    ) 
                    for x in layer_output_fragment_raw if x[0][0]!=None]
                layer_output_fragment_high = [
                    HyperLinearRegion_2D(
                        x[0][1],
                        HyperLinear_2D(torch.cat([x[1],l_high.linear.unsqueeze(0)],0))
                    ) 
                    for x in layer_output_fragment_raw if x[0][1]!=None]
                layer_output_fragment = HyperLinearOutput_2D(
                    [*layer_output_fragment_low,*layer_output_fragment_high]
                )  
            
            # append layer_output_fragment
            layer_output.extend(layer_output_fragment)

            if seeEachCut:
                
                plt.figure(f"layer:{layer_idx}; iterating over each region",dpi=50,layout="constrained")
                plt.get_current_fig_manager().window.setGeometry(0,0,800,400) #type:ignore
                
                # manual split
                plt.subplot(1,2,1)
                plt.title("manual")
                prev_layer_hyperlinear.region.plot()
                tqdm.tqdm.write(f">>>current layer's current region linear function:")
                for _l,idx in zip(layer_linear,range(layer_linear.shape[0])):
                    Linear_2D(_l).plot(prev_layer_hyperlinear.region,alwaysShow=True,label=f"{idx}")
                    
                    tqdm.tqdm.write(f"{_l}")
                plt.legend()

                # algorithm split
                plt.subplot(1,2,2)
                plt.title("algorithm")
                for x in layer_output_fragment:
                    x.region.plot()
                for hpl,idx in zip(layer_output_fragment,range(len(layer_output_fragment))):
                    tqdm.tqdm.write(f">>layer_output_fragment[{idx}]{hpl.linear}")
                
                plt.show()
     
        # turn layer_output to prev_layer_output
        prev_layer_output = layer_output
        result.append(result_layer)

        


    return result


    
# def prune_LinearRegion():
#     """
#     merge neighboring LinearRegion that 
#     """
#     pass

if __name__ == "__main__":
    hyperParameter = [
        [5,5,5],
        [10,10,10,10]
        # [16,16,16,16],
        # [32,32,32,32],
        # [64,64,64,64],
        # [128,128,128,128],
        # [20,20,20,20],
        # [40,40,40,40],
        # [60,60,60,60],
        # [80,80,80,80],
    ]

    # for each different hyperparameter model
        # for each initial w and b
            # for each pair of perpendicular line in a set

    ###############TODO get data ###############
    # TODO crank epoch to 50
    get_data = False
    if get_data:
        folder = Path("temp/2D_analysis"+ datetime.now().strftime(r"_%Y%m%d_%H%M%S"))
        folder.mkdir(parents=True)
        print(f">>> writing to {folder}")
        

        initialHyperLinearRegion = get_InitialRegion_2D(784)
        for channel in tqdm.tqdm(hyperParameter,desc=f"models"):
            m =ResNet(channel)
            
            
            for epoch in tqdm.tqdm(range(10),desc="epoch"):
                with torch.inference_mode():
                    result = get_LinearRegion_2D(
                        m,
                        initialHyperLinearRegion,
                        # seeEachCut=True
                    )
                    torch.save((m.accuracy(),result),folder.joinpath(f'{channel}_{epoch:02}'))
                    
                m.trainModel(1000)
    
    ###############TODO doRegionComparison ###############
    doRegionComparison = True
    if doRegionComparison:
        srcfolder = max(Path("temp").glob(r"2D_analysis*"),
                        key= lambda p: int(p.stem.split('_')[-1]),
                        )
        print(f">>> reading from {srcfolder}")

        folder = Path("result").joinpath(*srcfolder.parts[1:])
        folder.mkdir(parents=True,exist_ok=True)
        print(f">>> writing to {folder}")

        ############### region count comparison and accuracy comparisson ###############
        regionCount:dict[str,list] = {}
        accuracy:dict[str,list] = {}
        for file in srcfolder.iterdir():
            # identify the channel from file
            channel,epoch = file.stem.split("_")
            epoch = int(epoch)

            # dependency(append regionCount and accuracy):
            # make sure regionCount[channel] & accuracy[channel] exist
            if channel not in regionCount: 
                regionCount[channel] = []
                accuracy[channel] = []
            assert len(regionCount[channel]) == epoch, f"supposed to be at {len(regionCount[channel])} jumped to {epoch}"

            # append regionCount and accuracy
            acc,result = torch.load(file,weights_only=False)
            acc:float
            result:list[list[LinearOutput_2D]]   
            regionCount[channel].append(len(result[-1][0]))
            accuracy[channel].append(acc)
        # <<< setting up figure
        plt.figure(
            layout="constrained",
            figsize=(1080*3,1080,"px"),
            dpi=150
        )
        # +++ accuracy over epoch  
        plt.subplot(1,3,1)
        for channel,value in accuracy.items():
            plt.plot(value,'-o',label=channel)
        plt.legend()
        plt.ylabel("accuracy")
        plt.xlabel("epoch")
        # +++ regionCount over epoch 
        plt.subplot(1,3,2)
        for channel,value in regionCount.items():
            plt.plot(value,'-o',label=channel)
        plt.legend()
        plt.ylabel("regionCount")
        plt.xlabel("epoch")
        # +++ regionCount over -log(1-accuracy)
        plt.subplot(1,3,3)
        for channel,value in regionCount.items():
            points = torch.tensor([accuracy[channel],value])
            points[0,:] = -torch.log10(1-points[0,:])
            idx = points[0,:].argsort()
            points = points[:,idx].to(device="cpu")
            plt.plot(points[0,:],points[1,:],'-o',label=channel)
        plt.legend()
        plt.ylabel("regionCount")
        plt.xlabel("-log10(1-accuracy)")
        # >>> save and close figure
        _folder = folder.joinpath("regionCount")
        _folder.mkdir(exist_ok=True)
        plt.savefig(_folder.joinpath("figure.jpg"))
        with open(_folder.joinpath("README.txt"),'w') as fd:
            fd.write("""
in this experiment, every channel correspond to a single model. Unlike what the paper did, our only test each hyperparameter of the model only once. every model uses the same 2D input hyperplane that slice the [0,1]^in_dim input space. the same number of epoch are provided for each model
""")
        plt.show() #deleteme
        plt.close()

    ###############TODO doRegionDisplay ###############
        # plt.figure(
        #     layout="constrained",
        #     figsize=(1980*3,1080*3,"px"),
        #     dpi=150
        #     )
        # for l,l_idx in zip(result,range(len(result))):
        #     for node, node_idx in zip(l,range(len(l))):
        #         plt.subplot(len(result),len(l),l_idx*len(l)+node_idx+1)
        #         for x in node:
        #             x.region.plot()
        #         # tqdm.tqdm.write(f"{l_idx}{node_idx}={len(node)}") #deleteme
        # plt.savefig(f"result/2D_analysis/{channel}_allOutput_{_}.png")
        # # plt.show() #deleteme
        # plt.close()
        # # sys.exit() #deleteme


                

        # torch.load((m.accuracy(),result),folder.joinpath(f'{channel}_{epoch:02}'))
        # acc:float
        # result:list[list[LinearOutput_2D]]


        # # first pass
        # a = 1
        # b = 3
        # torch.save((a,b),"deleteme.tmp")

        # # second pass
        # a:int
        # b:int
        # a,b=(torch.load("deleteme.tmp"))
        # print(f"{a,b=}")

    sys.exit()

    

  

