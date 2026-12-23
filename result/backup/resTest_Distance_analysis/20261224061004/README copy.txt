
the main process is sampling 10000 points, and calculating its distance to the nearest boundary. the way distance are calculated are paraphrased from the paper. Which involved taking the minimum of, the distance between the input to the boundary created by each node. [this might be better place somewhere else] we are aware that this process will still take into account boundary that seperate region with the same linear function (at the node on the last layer), because it can't we can't proof that it could differentiate between those 2.

for comparison, we will run this algorithm on the following channel (the number of output each layer) [[16, 16, 16, 16], [32, 32, 32, 32], [20, 20, 20], [40, 40, 40], [60, 60, 60], [80, 80, 80]] number and size of channel, on top of that and finally this while process is repeated 15 times to account variation in weight and biases.

the model is first evaluated at initializaion.Then for the first epoch, the model is evaluated every step (10 times). The epoch after it are only evaluated at the end of that epoch.

from histogram from each channel. it seems that there is little variance between sample. training seems to slightly increases the variance. 

from distOverEpoch, similar to the paper's finding, the distance * neuron seems to increase as early training proceed and then platue or start to decrease.

from distOverNeuron, across model the distance * neuron appears to be roughly the same. altough model that uses more layer seem to have higher variance, it could even have slightly higher mean


