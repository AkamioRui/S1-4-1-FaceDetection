from datetime import datetime
import os
from pathlib import Path
from re import Match
import re
import shutil
from time import sleep, time
from typing import NamedTuple
from matplotlib import pyplot as plt

import torch
from tqdm import tqdm

zzz = Path('zzz')

# # write to zzz
# zzz.mkdir(parents=True,exist_ok=True)
# for idx in range(10):
#     torch.save(("content",idx),zzz.joinpath(f"{idx}.bin"))


# # read from zzz
# for x in zzz.iterdir():
#     print(f"{torch.load(x)=}")

# # # write to zzz
# shutil.rmtree(zzz)
# zzz.mkdir(parents=True)
# for idx in range(10):
#     zzz.joinpath(f"hh_{idx:02}").mkdir(exist_ok=True)

# a = sorted(zzz.iterdir(),key=lambda p: int(p.stem.split('_')[1]), reverse=True)

for x in tqdm(range(10),desc="layer1"):
    for y in tqdm(range(10),desc="--layer2"):
        for z in tqdm(range(10),desc="---layer3"):
            for w in tqdm(range(10),desc="----layer4"):
                for v in tqdm(range(10),desc="-----layer5"):
                    sleep(0.0001)