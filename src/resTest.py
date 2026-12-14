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

class Linear_2(torch.Tensor):
    """
    tensor representing ax+by-c as [a,b,c]
    """
    ############### formality (creation and visual) ###############
    def __new__(cls,WnB):
        obj = torch.as_tensor(WnB)
        assert obj.shape == (3,), f"{obj.shape=} should be (3,)"
        
        return obj.as_subclass(cls)
    def __call__(self,x:torch.Tensor):
        r"""
        tensor representing ax+by-c as [a,b,c]
        Args:
            x(tensor(...,2)): sets of 2D point.
        
        Returns:
            out(tensor(...,1)):  = (...,0)*a + (...,1)*b - c.
        """
        assert x.shape[-1] == 2, f"{x.shape=} should be (...,2)"

        return (x @ self[0:2] - self[2]).as_subclass(torch.Tensor)
    def __repr__(self):
        return f"{self[0]}*x + {self[1]}*y - {self[2]}"
# print("bad")
# a = Linear_2([-1,4,6,3])
# print("good")
# a = Linear_2([-1.,4.,6.])
# b = a(torch.tensor([[2.,3.],[1.,2.]]))
# print(f"{b=}") #tensor([4., 1.], device='cuda:0')


class Region_2(torch.Tensor):

    """
    ordered list of vertices forming a convex region.
    (vertice i connects to i+1)

    input:
    - an iterable that as_tensor can convert into tensor. dimension should be (>3,2)
    """
    ############### formality (creation and visual) ###############
    @staticmethod
    def __new__(cls,region):
        data = torch.as_tensor(region)
        assert data.shape[0] >= 3, f"{data.shape=} should be (>3,2)"
        assert data.shape[1] == 2, f"{data.shape=} should be (>3,2)"
        assert Region_2.isConvex(data), "list of vertex is not convex"

        return data.as_subclass(cls)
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
        return f"R = {','.join([x.tolist().__repr__() for x in self])}"
    def plot(self):
        """
        call showPlot instead
        
        this is a protected function, used for defining plot for children.
        """
        plt.plot(
            torch.cat([self[:,0],self[0:1,0]]).to(device="cpu"),
            torch.cat([self[:,1],self[0:1,1]]).to(device="cpu"),
            '-o'
        )
    def showPlot(self):
        plt.figure()
        self.plot()
        plt.show()

    ############### actuall move ###############
    def __truediv__(self,linear:Linear_2):
        """
        devide the region into 2: region with linear(x)>=0 and linear(x)<=0
        if ... 
        """
        # TODO finish description after code
        # before return assert convex
        # commit once done
        pass
# print("good data:")
# a = Region_2([[0.,0.],[1.,0.],[0.,1.]])
# a.showPlot()
# print("bad data:")
# a = Region_2([[0.,0.],[1.,0.],[0.1,0.1],[0.,1.]])


    

# class LinearRegion_2(Region_2,Linear_2):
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
