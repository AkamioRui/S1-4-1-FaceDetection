import torch


a = {
    'hi':2,
    4:5
}
torch.save(a,'deleme.pt')
b = torch.load('deleme.pt')
print(b)
