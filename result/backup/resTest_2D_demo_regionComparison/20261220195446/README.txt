
in this experiment, every channel (tuple of integer) correspond to a single model. every model uses the same 2D input hyperplane that slice the [0,1]^in_dim input space. the same number of epoch (10) are provided for each model. the region count and accuracy is obtained from averaging both result over 5 repetition. so that each model tries different weigth and bias, but the 2D input still the same.
[16,16,16,16],
[32,32,32,32],
# [64,64,64,64],# too big
# [128,128,128,128], #too big
[20,20,20],
[40,40,40],
[60,60,60],
# [80,80,80],# too big

one thing we can see is that number of region at initialization is very high compared to after some training
