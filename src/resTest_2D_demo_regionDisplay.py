
# %% import
import sys
from pathlib import Path
# unlike normal execution, cell-execution annoyingly doesnt put the file's parent folder in sys.path
if (_:=str(Path(__file__).parent)) not in sys.path: 
    sys.path.insert(0,_)


from datetime import datetime
import torch
torch.set_default_device(torch.accelerator.current_accelerator())


from resTest_2D_analysis import ResNet,get_InitialRegion_2D,get_LinearRegion_2D,LinearOutput_2D
from matplotlib import pyplot as plt
from tqdm import tqdm   




# %% initialize parameter

if "__main__" == __name__:    
    # changeable parameter
    hyperParameter = [
        [5,5,5],
        [7,7,7,7]
    ]
    totalepoch = 10
    totalRep = 5

    # any result from this file will be inside a folder with this name (it can still be located at different folder such as temp/[namespace] or result/[namespace])
    namespace = Path(Path(__file__).stem).joinpath(datetime.now().strftime(r"%Y%m%d%H%M%S"))

    # the actuall folder for cached data 
    tempfolder = Path("temp").joinpath(namespace)
    tempfolder.mkdir(parents=True)

    # the actuall folder for figure and other result from the test 
    resultfolder = Path("result").joinpath(namespace)
    resultfolder.mkdir(parents=True)
    with open(Path("result").joinpath(namespace,"README.txt"),'w') as fd:
            fd.write("""
    in this experiment, every channel (tuple of integer) correspond to a single model. every model uses the same 2D input hyperplane that slice the [0,1]^in_dim input space. the same number of epoch ({totalepoch}) are provided for each model. the region count and accuracy is obtained from averaging both result over {totalRep} repetition. so that each model tries different weigth and bias, but the 2D input still the same. Unlike what the paper did, we didn't merge region with the same gradient due to time constraint.
    """)


    # %% (skip if data is present) create data, store to tempfolder

      # 1 repetition (cus how you gon average region)f
    # for each model
    # given a 2d input display all node ouput 
    # at each stage of training
    #   at first epoch, display every train(6000) (use hook) 
    #   at later epoch, display at the end of epoch

    initialregion = get_InitialRegion_2D(784)
    print(f"{initialregion.linear.linear.device=}")
    print(f"{initialregion.region.region.device=}")
    
    for channel in tqdm(hyperParameter,desc="models"):
        m = ResNet(channel)

        
        # 0th epoch => save at *_0
        result = get_LinearRegion_2D(m,initialregion,
            tqdm_layer={ "desc": "--layer","leave":False},
            tqdm_hyperLinearRegion={ "desc": "----region","leave":False}
            )
        torch.save(
            result,
            tempfolder.joinpath(f"{channel}_{0:03}"),
        )

        # 1st epoch => train once (with hook to save at *_0_idx)
        idx = 1
        def hook(Module, _grad_in, _grad_out):
            global idx
            
            result = get_LinearRegion_2D(m,initialregion,
                tqdm_layer={ "desc": "--layer","leave":False},
                tqdm_hyperLinearRegion={ "desc": "----region","leave":False}
                )
            torch.save(
                result,
                tempfolder.joinpath(f"{channel}_{1:03}-{idx:03}"),
            )
            idx = idx + 1
        h = m.register_full_backward_hook(hook)
        m.trainModel(6000,tqdm_batch={ "desc": "--training","leave":False})
        h.remove()

        
        # rest of epoch  => save at *_idx
        for idx in range(1,totalepoch):
            idx += 1
            m.trainModel(6000,tqdm_batch={ "desc": "--training","leave":False})
            torch.save(
                get_LinearRegion_2D(m,initialregion,
                    tqdm_layer={ "desc": "--layer","leave":False},
                    tqdm_hyperLinearRegion={ "desc": "----region","leave":False}
                    ),
                tempfolder.joinpath(f"{channel}_{idx:03}"),
            )

    # %% render data in tempfolder to resultfolder
    




    # # while the result of this file appear in temp and result, it will be under the folder "namespace/"
    # namespace = Path(__file__).stem + datetime.now().strftime(r"_%Y%m%d_%H%M%S")
    
                
    
    # ###############TODO get data ###############
    # # TODO crank epoch to 50
    # get_data = False
    # if get_data:
    #     tempfolder = Path("temp").joinpath(namespace)
    #     tempfolder.mkdir(parents=True)
    #     print(f">>> writing data to tempfolder:{tempfolder}")

    #     initialHyperLinearRegion = get_InitialRegion_2D(784)
    #     for channel in tqdm(hyperParameter,desc=f"models"):
    #         m =ResNet(channel)
    #         for epoch in tqdm(range(10),desc="epoch"):
    #             with torch.inference_mode():
    #                 result = get_LinearRegion_2D(
    #                     m,
    #                     initialHyperLinearRegion,
    #                     # seeEachCut=True
    #                 )
    #                 torch.save((m.accuracy(),result),tempfolder.joinpath(f'{channel}_{epoch:02}'))
    #             m.trainModel(1000)

    
    # ###############TODO doRegionDisplay ###############
    #     # plt.figure(
    #     #     layout="constrained",
    #     #     figsize=(1980*3,1080*3,"px"),
    #     #     dpi=150
    #     #     )
    #     # for l,l_idx in zip(result,range(len(result))):
    #     #     for node, node_idx in zip(l,range(len(l))):
    #     #         plt.subplot(len(result),len(l),l_idx*len(l)+node_idx+1)
    #     #         for x in node:
    #     #             x.region.plot()
    #     #         # tqdm.write(f"{l_idx}{node_idx}={len(node)}") #deleteme
    #     # plt.savefig(f"result/2D_analysis/{channel}_allOutput_{_}.png")
    #     # # plt.show() #deleteme
    #     # plt.close()
    #     # # sys.exit() #deleteme

    
    # ###############TODO doRegionComparison ###############
    # doRegionComparison = True
    # if doRegionComparison:
    #     srcfolder = max(Path("temp").glob(r"2D_analysis*"),
    #                     key= lambda p: int(p.stem.split('_')[-1]),
    #                     )
    #     print(f">>> reading from {srcfolder}")

    #     folder = Path("result").joinpath(*srcfolder.parts[1:])
    #     folder.mkdir(parents=True,exist_ok=True)
    #     print(f">>> writing to {folder}")

    #     # region count comparison and accuracy comparisson 
    #     regionCount:dict[str,list] = {}
    #     accuracy:dict[str,list] = {}
    #     for file in srcfolder.iterdir():
    #         # identify the channel from file
    #         channel,epoch = file.stem.split("_")
    #         epoch = int(epoch)

    #         # dependency(append regionCount and accuracy):
    #         # make sure regionCount[channel] & accuracy[channel] exist
    #         if channel not in regionCount: 
    #             regionCount[channel] = []
    #             accuracy[channel] = []
    #         assert len(regionCount[channel]) == epoch, f"supposed to be at {len(regionCount[channel])} jumped to {epoch}"

    #         # append regionCount and accuracy
    #         acc,result = torch.load(file,weights_only=False)
    #         acc:float
    #         result:list[list[LinearOutput_2D]]   
    #         regionCount[channel].append(len(result[-1][0]))
    #         accuracy[channel].append(acc)
    #     # <<< setting up figure
    #     plt.figure(
    #         layout="constrained",
    #         figsize=(1080*3,1080,"px"),
    #         dpi=150
    #     )
    #     # +++ accuracy over epoch  
    #     plt.subplot(1,3,1)
    #     for channel,value in accuracy.items():
    #         plt.plot(value,'-o',label=channel)
    #     plt.legend()
    #     plt.ylabel("accuracy")
    #     plt.xlabel("epoch")
    #     # +++ regionCount over epoch 
    #     plt.subplot(1,3,2)
    #     for channel,value in regionCount.items():
    #         plt.plot(value,'-o',label=channel)
    #     plt.legend()
    #     plt.ylabel("regionCount")
    #     plt.xlabel("epoch")
    #     # +++ regionCount over -log(1-accuracy)
    #     plt.subplot(1,3,3)
    #     for channel,value in regionCount.items():
    #         points = torch.tensor([accuracy[channel],value])
    #         points[0,:] = -torch.log10(1-points[0,:])
    #         idx = points[0,:].argsort()
    #         points = points[:,idx].to(device="cpu")
    #         plt.plot(points[0,:],points[1,:],'-o',label=channel)
    #     plt.legend()
    #     plt.ylabel("regionCount")
    #     plt.xlabel("-log10(1-accuracy)")
    #     # >>> save and close figure
    #     _folder = folder.joinpath("regionCount")
    #     _folder.mkdir(exist_ok=True)
    #     plt.savefig(_folder.joinpath("figure.jpg"))
        
    #     plt.show() #deleteme
    #     plt.close()


    

  

