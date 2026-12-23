# %% (mandatory) import 
from datetime import datetime
from functools import partial
import glob
from math import ceil
from pathlib import Path
import sys
from warnings import filterwarnings

from matplotlib import pyplot as plt
import matplotlib
import matplotlib.axes
import torch
import torchvision
from tqdm.auto import tqdm #TODO handle tqdm for cli

    
if (_:=str(Path(__file__).parent)) not in sys.path: sys.path.insert(0,_)
from resTest_model import ResNet

device = torch.accelerator.current_accelerator()
filterwarnings("ignore",r".*torch.jit.script.*")
filterwarnings("ignore",r".*Full backward hook.*")
# %% (mandatory) initialize
if __name__=="__main__":
    hyperParameter = [
        # [5,5,5],
        # [3,3,3,3],
        [16,16,16,16],
        [32,32,32,32],
        # [64,64,64,64], #too bib
        # [128,128,128,128], #too bib
        [20,20,20],
        [40,40,40],
        [60,60,60],
        [80,80,80],
    ]
    totalpoints = 10000 #TODO change to 10000 or 100
    totalEpoch = 10 
    totalRep = 15 #TODO change to 15 or 3

    get_namespace = lambda: Path(Path(__file__).stem).joinpath(datetime.now().strftime(r"%Y%m%d%H%M%S"))
    get_tempFolder = lambda: Path("temp").joinpath(get_namespace())
    get_resultFolder = lambda: Path("result").joinpath(get_namespace())
# %% create folder, then data
    # file [channel]_[rep] ==> {label:[epoch-train], data:[distance list]}
    # destination folder
    tempFolder = get_tempFolder()
    tempFolder.mkdir(parents=True)

    # find mean and variance to point dataloader
    class myPoints(torch.utils.data.Dataset):
        def __init__(self,length):
            mnist_data = torchvision.datasets.MNIST('myDataset',        
                download=True,
                train=True,
                transform=torchvision.transforms.Compose([
                    torchvision.transforms.ToTensor(),
                    torchvision.transforms.Lambda(lambda x: x.flatten())
                ])
            )
            mnist_tensor,_ = next(iter( torch.utils.data.DataLoader(mnist_data,batch_size=len(mnist_data))))
            mnist_tensor:torch.Tensor 
            mnist_tensor = mnist_tensor.to(device = device)
            
            self.mean = torch.mean(mnist_tensor,0)
            self.std = torch.std(mnist_tensor,0).sqrt()
            self.length = length
        def __len__(self):
            return self.length
        def __getitem__(self, key):
            if not 0<=key<self.length:
                raise IndexError(key)
            return torch.normal(self.mean,self.std).to(device=device)
    dataloader = torch.utils.data.DataLoader(myPoints(totalpoints),100)

    def store_distance(channel:list[int],rep_idx:int):
        m= ResNet(channel) # TODO change to channel
        
        # all linear layer with relu at the end
        linearLayer = [_ for _ in m.modules() if isinstance(_,torch.nn.Linear)] 
        linearLayer.pop() 

        # get l(x):tensor(dim,) from each layer
        # wrapped in function to be passed to jacfwd
        def get_linearOutput(x,
                m:ResNet,
                linearLayer:list[torch.nn.Linear]
            ):
            # ## from outside
            # m:ResNet
            # linear_layer:list[torch.nn.Linear]
            layer_output:list[torch.Tensor] = []

            # m(x) -> need hook & remove hook
            hook_handle = []
            for layer in linearLayer:
                def get_output(module, args, output):
                    layer_output.append(output)
                hook_handle.append(layer.register_forward_hook(get_output))
            m(x)
            [_.remove() for _ in hook_handle]
            
            # return (layer_output,layer_output)
            return (
                torch.stack(layer_output,dim=0),
                torch.stack(layer_output,dim=0)
                )
    
        def get_distance(x:torch.Tensor,
                m:ResNet,
                linearLayer:list[torch.nn.Linear]               
            ):
            assert len(x.shape) == 1, f"{len(x.shape)=},not == 1"
            # running jacfwd
            layer_grad,layer_output = torch.func.jacfwd(
                partial(get_linearOutput,m = m,linearLayer = linearLayer)
            ,has_aux=True)(x)
            layer_grad:torch.Tensor
            layer_output:torch.Tensor

            # compute l(x)/||grad of l(x)||
            layer_grad_normed:torch.Tensor = torch.linalg.vector_norm(layer_grad, ord=2, dim=-1)
            layer_dist = layer_output.abs()/layer_grad_normed
            dist = layer_dist.amin()
            return dist

        def get_distance_list(
                m:ResNet,
                linearLayer:list[torch.nn.Linear] 
            ):
            distance_list = []
            for point in dataloader:
                _data = torch.vmap(
                    partial(get_distance,m = m,linearLayer = linearLayer),
                    chunk_size= 25
                )(point)
                distance_list.append(_data.detach().to(device="cpu"))
            distance_list = torch.cat(distance_list,0)
            return distance_list


        train_step_count = 10
        data = {
                "label":[
                    f"{0:03}",
                    *[f"{1:03}.{_:03}" for _ in range(train_step_count) if totalEpoch>0],# range must divide 60000
                    *[f"{_+1:03}" for _ in range(1,totalEpoch)],
                ],
                "data":[]
            }
        

        with tqdm(total=len(data["label"]),
                desc="epoch",
                leave=False
            ) as tqdm_epoch:
            
            # epoch 0. 
            data["data"].append(get_distance_list(m,linearLayer))
            tqdm_epoch.update()

            
            # epoch 1
            batch_size = ceil(60000/train_step_count)
            if totalEpoch > 1:
                def hook(module, args, output):
                    data["data"].append(get_distance_list(m,linearLayer))
                    tqdm_epoch.update()
                try:
                    h = m.register_full_backward_hook(hook)
                    m.trainModel(batch_size,tqdm_batch={ 
                        "desc":"train",
                        "leave":False
                        })
                finally:
                    h.remove()

                    
            # epoch rest
            for _ in range(1,totalEpoch):
                m.trainModel(batch_size,tqdm_batch={ 
                    "desc":"train",
                    "leave":False
                    })
                data["data"].append(get_distance_list(m,linearLayer))    
                tqdm_epoch.update() 

        torch.save(data,tempFolder.joinpath(f'{channel}_{rep_idx:03}'))

    for channel in tqdm(hyperParameter,desc="models"):
        for rep_idx in tqdm(range(totalRep),desc="reps",
                leave=False
            ):
            store_distance(channel,rep_idx)

# %% render result
    # create result folder
    resultFolder = get_resultFolder()
    resultFolder.mkdir(parents=True)
    srcfolder = max( 
        get_tempFolder().joinpath('..').iterdir(),
        key=lambda p: int(p.stem)                    
    )# the most recent tempfolder
    fig_setting={
        'figsize':(1980,1080,"px"),
        'dpi':100,
        'layout':'constrained'
    }

    # find list of channel
    # not using hyperparameter, so channel list sync with the most recent tempfolder
    list_channel = set()
    for file in srcfolder.iterdir():
        list_channel.add(file.stem.split('_')[0])
    list_channel = list(list_channel)

# %% (1/4) per channel hist
    # per channel hist
    def make_hist(channel):
        # load data
        data:dict[str,list[torch.Tensor]] = {}
        for file in srcfolder.glob(glob.escape(f"{channel}")+"*"):
            _=torch.load(file)
            for label,value in zip(_["label"],_["data"]):
                if label not in data: 
                    data[label] = []
                data[label].append(value)
        # for label,value in data.items():
            # print(f"{label, len(value), value[0].shape=}")
            # label, len(value), value[0].shape=('000', 3, torch.Size([100]))

        # histogram {distance for each rep} 
        fig,axs = plt.subplots(4,5,squeeze=False,**fig_setting)
        _ = torch.cat(
            [torch.cat(value) for _,value in data.items()]
        )
        extent= (_.min().item(),_.max().item())
        for (epoch,value),ax in zip(data.items(),axs.flat):
            ax:matplotlib.axes.Axes
            ax.set_title(epoch)
            ax.set_ylabel("number of instance")
            ax.set_xlabel("distance")
            ax.hist(value,range=extent) 
        # plt.show() #deleteme
        plt.savefig(resultFolder.joinpath(f'{channel}_hist'))
    for channel in list_channel:
        make_hist(channel)

    def make_aggregate_figure():
        pass
#  %% (2/4) aggregate channel figure::load data
    # aggregate channel figure
    
    
        
        # load data
        data:torch.Tensor # [channel,rep,epoch]->avg
        # order [channel_list,small to big,epoch]->avg
        epoch_label:list[str] = None #type:ignore

        
        channel_rep_epoch:list[torch.Tensor] = [] # [channel]->[rep,epoch]->avg
        for channel in list_channel:
            rep_epoch = []
            sorted_file = sorted(
                srcfolder.glob(glob.escape(f"{channel}")+"*"),
                key=lambda p: int(p.stem.split('_')[1])
            )
            for file in sorted_file:
                _=torch.load(file)
                rep_epoch.append(
                    # [epoch]->avg
                    torch.stack(_["data"],dim=0).mean(1)
                )
                if epoch_label ==None :
                    epoch_label = _["label"]
            channel_rep_epoch.append(
                torch.stack(rep_epoch,dim=0)
            )
        data:torch.Tensor = torch.stack(channel_rep_epoch,dim=0)
        # print(f"{data.shape=}") #1,3,20
        
        # %% (3/4) aggregate channel figure::plot dist over neuron
        # subplot[epoch], dist over neuron(from channel) 
        _fig_setting = dict(fig_setting)
        _fig_setting.pop("figsize")
        fig,axs = plt.subplots(
            ceil(data.shape[2]/5),5,
            squeeze=False,
            figsize= (1980*2,1080*2,"px"),
            **_fig_setting
        )
        for epoch_idx,ax in zip(range(data.shape[2]),axs.flat):
            ax:matplotlib.axes.Axes
            ax.set_title(f"{epoch_label[epoch_idx]}")
            ax.set_ylabel("(distance2boundary)*neuron")
            ax.set_xlabel("neuron")
            
            
            for channel,c_idx in zip(list_channel,range(len(list_channel))):
                channel:str
                neuron = sum([int(x) for x in channel[1:-1].split(',')])

                _=(data[c_idx,:,epoch_idx]*neuron).tolist()
                ax.scatter([neuron]*len(_),_, label=channel) 
            ax.legend()
        # plt.show() #deleteme
        
        plt.savefig(resultFolder.joinpath(f"distOverNeuron"))
        
        # %% (4/4) aggregate channel figure::plot dist*neuron over epoch
        
        # dist*neuron over epoch
        
        plt.figure(**fig_setting)
        
        plt.ylabel("(distance2boundary)*neuron")
        plt.xlabel("epoch")
        for c_idx in range(len(list_channel)):
            channel:str = list_channel[c_idx]
            neuron = sum([int(x) for x in channel[1:-1].split(',')])

            _=(data[c_idx,:,:].mean(0)*neuron).tolist()
            plt.scatter(epoch_label,_, label=channel) 
        plt.legend()
        # plt.show() #deletem
        plt.savefig(resultFolder.joinpath(f"distOverEpoch"))
# %% documentation
    # make_aggregate_figure()
    # documentation
    with open(resultFolder.joinpath("README.txt"),'w') as fd:
        fd.write(f"""
the main process is sampling {totalpoints} points, and calculating its distance to the nearest boundary. the way distance are calculated are paraphrased from the paper. Which involved taking the minimum of, the distance between the input to the boundary created by each node. [this might be better place somewhere else] we are aware that this process will still take into account boundary that seperate region with the same linear function (at the node on the last layer), because it can't we can't proof that it could differentiate between those 2.

for comparison, we will run this algorithm on the following channel (the number of output each layer) {hyperParameter} number and size of channel, on top of that and finally this while process is repeated {totalRep} times to account variation in weight and biases.

the model is first evaluated at initializaion.Then for the first epoch, the model is evaluated every step (10 times). The epoch after it are only evaluated at the end of that epoch.

from histogram from each channel. it seems that there is little variance between sample. training seems to slightly increases the variance. 

from distOverEpoch, similar to the paper's finding, the distance * neuron seems to increase as early training proceed and then platue or start to decrease.

from distOverNeuron, across model the distance * neuron appears to be roughly the same. altough model that uses more layer seem to have higher variance, it could even have slightly higher mean


""")



        
    
            
    




    

  


# %%
