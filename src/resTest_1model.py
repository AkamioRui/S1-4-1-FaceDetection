import sys

from matplotlib import pyplot as plt

import torch
import torchvision
import tqdm

torch.set_default_device(torch.accelerator.current_accelerator())
torch.set_default_dtype(torch.float64)
class ResNet(torch.nn.Module):
    """
    input -> preceptron + ReLU --> preceptron + ReLU --(+ its input)--> ... 
    - weight = he-init
    - bias = normal(0,var = 1E-6)
    
    Args:
        channel(list[int]): each channel must be the same size
    
    .. traning::
    - data = MNIST
    - optimizer = adam (lr=1E-3)
    - loss = CrossEntropyLoss
    """
    def __init__(self, channel:list[int]):
        super().__init__()

        # create submodule
        in_features = 784 #from MNIST
        out_features = 10 #from MNIST
        in_out = zip([in_features,*channel],channel)
        self.linear = torch.nn.ModuleList([
            *[torch.nn.Sequential(torch.nn.Linear(i,o),torch.nn.ReLU()) for i,o in in_out],
            torch.nn.Linear(channel[-1],out_features),
        ]) 
        

        # he_init
        def he_init(m):
            if isinstance(m,torch.nn.Linear):
                torch.nn.init.kaiming_normal_(m.weight,mode="fan_in",nonlinearity="relu")
                torch.nn.init.normal_(m.bias,mean=0,std=1E-12)
        self.apply(he_init)

        # for training
        self.device = next(self.parameters()).device
        self.dtype = next(self.parameters()).dtype
        tf = torchvision.transforms.Compose( [
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Lambda(lambda i: i.flatten()),
        ])
        self.data_train = torchvision.datasets.MNIST('myDataset',train=True,download=True,transform=tf)
        self.data_eval = torchvision.datasets.MNIST('myDataset',train=False,download=True,transform=tf)
        self.optimizer = torch.optim.Adam(self.parameters(),lr=1E-3)
        self.loss = torch.nn.CrossEntropyLoss(reduction='sum')

        
                
    def __call__(self,input:torch.Tensor)->torch.Tensor:
        result = input
        
        result = self.linear[0](result)
        for linear in self.linear[1:-1]:
            result = linear(result) + result
        result = self.linear[-1](result)
        return result
        # TODO test __call__
    def train(self,batch_size:int):
        """
        train for a single epoch
        """
    
        for data,target in torch.utils.data.DataLoader(self.data_train,batch_size):
            data = data.to(device=self.device,dtype=self.dtype)
            target = target.to(device=self.device,dtype=self.dtype)

            self.optimizer.zero_grad()
            pred = self(data)
            # input: (batchNumber,channel)
            # output: (batchNumber,) of class indecies
            loss: torch.Tensor = self.loss(pred,target)
            loss.backward()
            self.optimizer.step()
        return loss.item()
    # acc = 95%-98%
        # TODO need test
        
        pass
    def accuracy(self):
        # TODO get % accuracy from all eval dataset
############### test ###############
if __name__ == '__main__':

    model = ResNet([20,20,20])

    # # __init__ he-init
    # plt.figure(layout='constrained')
    # for (name,p),i in zip(model.named_parameters(),range(9)):
    #     plt.subplot(4,4,i+1)
    #     plt.title(name)
    #     plt.hist(p.flatten().detach().to(device='cpu'))
    # plt.show()

    # # __init__ train data
    # img,train = model.data_train[0]
    # print(f"{(img.reshape(28,28),train)=}")
    # plt.figure()
    # plt.imshow(img) 
    # plt.show()

    # __call__ by looking at grad_fn
    # data,_ =next (iter (torch.utils.data.DataLoader(model.data_train,3)))
    # data:torch.Tensor 
    # data = data.to(device=model.device,dtype=model.dtype)
    # output = model(data)

    # var_name = {id(p):n for n,p in model.named_parameters()}
    # def print_gradFn(
    #         grad_fn:torch.autograd.graph.Node,
            
    #         depth:int=0
    #     ):
    
    #     if hasattr( grad_fn,'variable'):
    #         a = var_name.get(id(grad_fn.variable),"?") #type:ignore
    #     else:
    #         a = f"{grad_fn}"
    #     print(f"{depth:2}"+"   "*depth+a)
    #     for g,_ in grad_fn.next_functions:
    #         if g != None:
    #             print_gradFn(
    #                 g,
    #                 depth+1
    #             )
    # assert output.grad_fn 
    # print_gradFn(output.grad_fn)

    loss_value = []
    for _ in tqdm.tqdm(range(10)):
        loss_value.append( model.train(300))
    print(f"{loss_value=}")



sys.exit()
############### get dataset ###############












    

 