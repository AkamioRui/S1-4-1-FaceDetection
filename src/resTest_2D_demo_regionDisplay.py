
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

    # any result from this file will be inside a folder with this name (it can still be located at different folder such as temp/[namespace] or result/[namespace])
    namespace = Path(Path(__file__).stem).joinpath(datetime.now().strftime(r"%Y%m%d%H%M%S"))

    # the actuall folder for cached data 
    tempfolder = Path("temp").joinpath(namespace)
    

    # the actuall folder for figure and other result from the test 
    resultfolder = Path("result").joinpath(namespace)
    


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

    tempfolder.mkdir(parents=True)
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
    resultfolder.mkdir(parents=True)
    with open(Path("result").joinpath(namespace,"README.txt"),'w') as fd:
            fd.write(f"""
    in this experiment, every channel (tuple of integer) correspond to a single model. every model uses the same 2D input hyperplane that slice the [0,1]^in_dim input space. the same number of epoch ({totalepoch}) are used to train each model. the 0th figure capture the region before training. For the first epoch, the region is captured every step of training. Later epoch region are captured after each epoch ends. The color of the region are only to distinguish between region, it doesn't imply that the same color corespond to the same region. Unlike what the paper did, we didn't merge region with the same gradient due to time constraint.
    """)
    srcfolder = max(tempfolder.joinpath("..").iterdir(),
                       key = lambda p: int(p.stem)
                    )

    # convert each file into figure
    for file in tqdm(srcfolder.iterdir(),desc="rendering"):
        # load data
        result: list[list[LinearOutput_2D]] = torch.load(file,weights_only=False)

        # render data
        plt.figure(
            layout="constrained",
            figsize=(1980*3,1080*3,"px"),
            dpi=150
            )
        for l,l_idx in zip(result,range(len(result))):
            for node, node_idx in zip(l,range(len(l))):
                plt.subplot(len(result),len(l),l_idx*len(l)+node_idx+1)
                for x in node:
                    x.region.plot()
        plt.savefig(resultfolder.joinpath(f"{file.stem}.png"))
        plt.close()
