import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys

import torch
from torch import optim
from torch import nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18,ResNet18_Weights

import random
import cv2

from network import Net
filepath=sys.argv[1]

def convert_scale(x,mid):
    return mid/(mid+x)


transform = transforms.Compose([transforms.ToTensor()])
def convert(path,net):
    image = cv2.imread(path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    inputs=transform(image)
    with torch.no_grad():
        output=net(inputs.unsqueeze(0))

        depth_map=output.exp()
    return depth_map

net=Net()
net.load_state_dict(torch.load("/homes/hstarkey/CS360_Project_2/valmodels/epoch2.pt"))

out=convert(filepath,net)
mid=torch.median(out)
out=out.resize(96,128)
#print(out.tolist())
result=out.detach().apply_(lambda x: convert_scale(x, mid))
#print(result.tolist())
transform2=transforms.ToPILImage()
img=transform2(result)
img.save("depth_map.png")