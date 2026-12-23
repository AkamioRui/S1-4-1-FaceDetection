import torch
from resTest_2D_analysis import HyperLinearRegion_2D,HyperLinear_2D,HyperLinearOutput_2D, Region_2D
# %% 
()

layer_output_fragment = HyperLinearOutput_2D([
    HyperLinearRegion_2D(Region_2D([[0,0],[0,1],[1,0]]),HyperLinear_2D(torch.zeros(0,3)))
])

# # deleteme
# cpu here
print(f"{[x.linear.linear.device for x in layer_output_fragment]}")


# TODO after button show up conda install ipykernel 
# %%
