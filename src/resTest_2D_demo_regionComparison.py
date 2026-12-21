from datetime import datetime
from pathlib import Path

import torch

from resTest_2D_analysis import ResNet,get_InitialRegion_2D,get_LinearRegion_2D,LinearOutput_2D
from matplotlib import pyplot as plt
from tqdm import tqdm   
if __name__ == "__main__":
    # for each different hyperparameter model
            # for each initial w and b
                # for each pair of perpendicular line in a set
    hyperParameter = [
        [5,5,5],
        # [16,16,16,16],
        # [32,32,32,32],
        # [64,64,64,64],# my ram insufficient
        # [128,128,128,128], #my ram insufficient
        # [20,20,20],
        # [40,40,40],
        # [60,60,60],
        # [80,80,80],# my ram insufficient
    ]
    totalepoch = 10
    totalRep = 5

    # while the result of this file appear in temp and result, it will be under the folder "namespace/"
    namespace = Path(Path(__file__).stem).joinpath(datetime.now().strftime(r"%Y%m%d%H%M%S"))
    resultfolder = Path("result").joinpath(namespace)
    resultfolder.mkdir(parents=True,exist_ok=True)
    tempfolder = Path("temp").joinpath(namespace)
    tempfolder.mkdir(parents=True,exist_ok=True)
    

    with open(Path("result").joinpath(namespace,"README.txt"),'w') as fd:
        fd.write(f"""
in this experiment, every channel (tuple of integer) correspond to a single model. every model uses the same 2D input hyperplane that slice the [0,1]^in_dim input space. the same number of epoch ({totalepoch}) are provided for each model. the region count and accuracy is obtained from averaging both result over {totalRep} repetition. so that each model tries different weigth and bias, but the 2D input still the same. Unlike what the paper did, we didn't merge region with the same gradient due to time constraint.
[16,16,16,16],
[32,32,32,32],
# [64,64,64,64],# too big
# [128,128,128,128], #too big
[20,20,20],
[40,40,40],
[60,60,60],
# [80,80,80],# too big

one thing we can see is that number of region at initialization is very high compared to after some training
""")
                
    
    ############### get data ###############
    get_data = True
    if get_data:
        print(f">>> writing data to tempfolder:{tempfolder}")
        
        initialHyperLinearRegion = get_InitialRegion_2D(784)
        for rep_idx in tqdm(range(totalRep),desc="repetition",position=0,leave=False): 
            # save each channel each epoch's (acc, and linearRegion)
            for channel in tqdm(hyperParameter,desc=f"--models",position=1,leave=False):
                m =ResNet(channel)
                for epoch in tqdm(range(totalepoch),desc="----epoch",position=2,leave=False):
                    with torch.inference_mode():
                        result = get_LinearRegion_2D(
                            m,
                            initialHyperLinearRegion,
                            # seeEachCut=True
                            tqdm_layer= {"desc":"------splitLayer","position":3,"leave":False},
                            tqdm_hyperLinearRegion={"desc":"--------splitRegion","position":4,"leave":False},
                        )
                        torch.save((m.accuracy(),result),tempfolder.joinpath(f'{channel}_{epoch:02}'))
                    m.trainModel(1000,tqdm_batch={"desc":"------train","position":3,"leave":False})
            
            # get region count comparison and save it 
            regionCount:dict[str,list[list]] = {}
            accuracy:dict[str,list[list]] = {}
            # TODO regionCount,accuracy are not list of list, fix display
            for file in tempfolder.iterdir():
                # identify the channel from file
                _ = file.stem.split("_")
                if len(_) != 2: continue
                channel,epoch = _

                
                epoch = int(epoch)

                # dependency(append regionCount and accuracy):
                # make sure regionCount[channel] & accuracy[channel] exist
                if channel not in regionCount: 
                    regionCount[channel] = [[]]
                    accuracy[channel] = [[]]
                
                # append regionCount and accuracy
                acc,result = torch.load(file,weights_only=False)
                acc:float
                result:list[list[LinearOutput_2D]]   
                regionCount[channel][0].append(len(result[-1][0]))
                accuracy[channel][0].append(acc)
            # record regionCount and accuracy in tallyfile
            tallyfile = tempfolder.joinpath("tally")
            if tallyfile.is_file():
                old_regionCount,old_accuracy= torch.load(tallyfile)
                old_regionCount:dict[str,list]
                old_accuracy:dict[str,list]

                for channel, value in old_accuracy.items():
                    accuracy[channel].extend(value)
                for channel, value in old_regionCount.items():
                    regionCount[channel].extend(value)
            torch.save((regionCount,accuracy),tallyfile)
       

    ############### doRegionComparison ###############
    doRegionComparison = True
    if doRegionComparison:
        srcfolder = sorted(Path("temp").joinpath(namespace,"..").iterdir(),
                        key= lambda p: int(p.stem.split('_')[-1]),
                        reverse=True
                        )[1]
        print(f">>> reading from {srcfolder}")
        print(f">>> writing to {resultfolder}")

        # load data
        regionCount,accuracy = torch.load(srcfolder.joinpath('tally'))
        print(f"{regionCount=}")
        print(f"{accuracy=}")
        regionCount_avg = {key: (torch.tensor(value).sum(0)/len(value)).tolist() for key, value in regionCount.items()}
        accuracy_avg = {key: (torch.tensor(value).sum(0)/len(value)).tolist() for key, value in accuracy.items()}
        
        
        # <<< setting up figure
        plt.figure(
            layout="constrained",
            figsize=(1080*3,1080,"px"),
            dpi=150
        )
        # +++ accuracy over epoch  
        plt.subplot(1,3,1)
        for channel,value in accuracy_avg.items():
            plt.plot(value,'-o',label=channel)
        plt.legend()
        plt.ylabel("accuracy")
        plt.xlabel("epoch")
        # +++ regionCount over epoch 
        plt.subplot(1,3,2)
        for channel,value in regionCount_avg.items():
            plt.plot(value,'-o',label=channel)
        plt.legend()
        plt.ylabel("regionCount")
        plt.xlabel("epoch")
        # +++ regionCount over -log(1-accuracy)
        plt.subplot(1,3,3)
        for channel,value in regionCount_avg.items():
            points = torch.tensor([accuracy_avg[channel],value])
            points[0,:] = -torch.log10(1-points[0,:])
            idx = points[0,:].argsort()
            points = points[:,idx].to(device="cpu")
            plt.plot(points[0,:],points[1,:],'-o',label=channel)
        plt.legend()
        plt.ylabel("regionCount")
        plt.xlabel("-log10(1-accuracy)")
        # >>> save and close figure
        plt.savefig(resultfolder.joinpath("figure.jpg"))
        
        
        plt.close()



    

  

