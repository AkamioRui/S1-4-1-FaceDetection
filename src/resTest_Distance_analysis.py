import sys
from typing import Sequence

from matplotlib import pyplot as plt

import torch
import torchvision
from resTest_model import ResNet

# average Dist
    # for 15 initial w and b
        # done at init, and after 
            # for 10000 points n(mean,var from MNIST)
