import sys

from matplotlib import pyplot as plt

import torch
import torchmetrics
import torchvision
import tqdm.auto as tqdm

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
        """all node at inference is here (as a ModuleList)"""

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
        """lr = 1E-3"""
        self.loss = torch.nn.CrossEntropyLoss(reduction='sum')
                
    def forward(self,input:torch.Tensor)->torch.Tensor:
        result = input
        
        result = self.linear[0](result)
        for linear in self.linear[1:-1]:
            result = linear(result) + result
        result = self.linear[-1](result)
        return result
        
    def trainModel(
            self,
            batch_size:int,
            *,
            tqdm_batch:dict=dict({"desc":"trainModel_batchnumber"})
        ):
        """
        train for a single epoch
        """
        dataloader = torch.utils.data.DataLoader(self.data_train,batch_size)
        
        for data,target in tqdm.tqdm(dataloader,**tqdm_batch):
            data = data.to(device=self.device,dtype=self.dtype)
            target = target.to(device=self.device)

            self.optimizer.zero_grad()
            pred = self(data)
            # input: (batchNumber,channel)
            # output: (batchNumber,) of class indecies
            loss: torch.Tensor = self.loss(pred,target)
            loss.backward()
            self.optimizer.step()
        # acc = 95%-98%
        
    def accuracy(self):
        
        # self.eval()
        with torch.no_grad():
            for data, target in torch.utils.data.DataLoader(self.data_eval,len(self.data_eval)):
            # for data, target in torch.utils.data.DataLoader(self.data_eval,3):
                data:torch.Tensor = data.to(device=self.device,dtype=self.dtype)
                target:torch.Tensor = target.to(device=self.device,dtype=self.dtype)

                pred = self(data).argmax(1)
                correct = (target == pred).sum()
                total = target.shape[0]
                return (correct/total).detach().item()
        # self.train()

############### test ###############
# if __name__ == '__main__':

    # model = ResNet([20,20,20])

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

    # accuracy; % correct / all dataset
    # print(f"{model.accuracy()=}")
    

    # # train; loss should go down and acc should go up
    # loss_value = []
    # acc_value = []

    # hook = [
    #     model.loss.register_forward_hook(lambda m,i,o: loss_value.append(o.detach().item())),
    #     model.loss.register_forward_hook(lambda m,i,o: acc_value.append(model.accuracy())),
    # ]
    # for _ in tqdm.tqdm(range(1),desc="epoch"):model.trainModel(1000)
    # [h.remove() for h in hook]

    # plt.subplot(2,1,1)
    # plt.title("acc")
    # plt.plot(acc_value)

    # plt.subplot(2,1,2)
    # plt.title("loss")
    # plt.plot(loss_value)

    # plt.show()













    

 