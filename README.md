# file structure
- `requirements.txt` list of conda dependencies
- `src/` stores python file that can be run to reproduce the result
- `temp/` stores binary data. it's files is in the format `[origin_file]/[datetime]`
- `result/` stores figures and other result. it's files is in the format `[origin_file]/[datetime]`
- `myDataset/` folder that store all datasets. downloaded from torchvision 

# running the code
- create a conda environment with dependencies specified in `requirements.txt`

## running xyTest
this test rediscover the empirical findings that the output of all node in a fully connected model (with ReLU) are all piecewise linear function. it also discover that some learning method took too long to aggregate.
- TODO review xyTest



## running resTest_2D 

- only run `resTest_*demo*` the rest are library files
- `resTest_2D_demo_regionComparison` has 2 parts
```py
############### get data ###############
    get_data = False #toggle this to create,train,store information about model
    # if you already have, toggle this off to skip this step
```
```py
- ###############TODO doRegionComparison ###############
    doRegionComparison = True #this render the figure
```


hi