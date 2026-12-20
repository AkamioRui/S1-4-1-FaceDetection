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
    # while the result of this file appear in temp and result, it will be under the folder "namespace/"
    namespace = Path(__file__).stem + datetime.now().strftime(r"_%Y%m%d_%H%M%S")
    with open(Path("result").joinpath(namespace,"README.txt"),'w') as fd:
        fd.write("""
in this experiment, every channel correspond to a single model. Unlike what the paper did, our's only test each hyperparameter of the model only once. every model uses the same 2D input hyperplane that slice the [0,1]^in_dim input space. the same number of epoch are provided for each model
""")
                
    
    ###############TODO get data ###############
    # TODO crank epoch to 50
    get_data = False
    if get_data:
        tempfolder = Path("temp").joinpath(namespace)
        tempfolder.mkdir(parents=True)
        print(f">>> writing data to tempfolder:{tempfolder}")

        initialHyperLinearRegion = get_InitialRegion_2D(784)
        for channel in tqdm(hyperParameter,desc=f"models"):
            m =ResNet(channel)
            for epoch in tqdm(range(10),desc="epoch"):
                with torch.inference_mode():
                    result = get_LinearRegion_2D(
                        m,
                        initialHyperLinearRegion,
                        # seeEachCut=True
                    )
                    torch.save((m.accuracy(),result),tempfolder.joinpath(f'{channel}_{epoch:02}'))
                m.trainModel(1000)

    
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
        #         # tqdm.write(f"{l_idx}{node_idx}={len(node)}") #deleteme
        # plt.savefig(f"result/2D_analysis/{channel}_allOutput_{_}.png")
        # # plt.show() #deleteme
        # plt.close()
        # # sys.exit() #deleteme

    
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

        # region count comparison and accuracy comparisson 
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
        
        plt.show() #deleteme
        plt.close()


    

  

