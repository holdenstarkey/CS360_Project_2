import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
from torch import optim
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18,ResNet18_Weights

class Net(nn.Module):
    def __init__(self):
        super(Net,self).__init__()
        self.resnet=resnet18(weights=ResNet18_Weights.DEFAULT)
        #Removes the layers of Resnet18 which we don't use
        self.resnet.fc=nn.Identity()
        self.resnet.avgpool=nn.Identity()
        self.compression=nn.Conv2d(512,64,1)
        self.cnn=nn.Sequential(
            nn.Conv2d(3,10,5,padding=2,stride=2),
            nn.GroupNorm(2,10),
            nn.ReLU(),
            nn.Conv2d(10,16,5,padding=2,stride=2),
            nn.GroupNorm(4,16),
            nn.ReLU(),
            nn.Conv2d(16,32,5,padding=2,stride=2),
            nn.GroupNorm(8,32),
            nn.ReLU(),
            nn.Conv2d(32,32,5,padding=2,stride=1),
            nn.GroupNorm(8,32),
            nn.ReLU())
        self.fusion=nn.Sequential(
            nn.Conv2d(96,64,3,padding=1),
            nn.GroupNorm(8,64),
            nn.ReLU(),
            nn.Conv2d(64,32,3,padding=1),
            nn.GroupNorm(8,32),
            nn.ReLU(),
            nn.Conv2d(32,1,1))
    def forward(self,x):
        r=self.resnet
        res=r.relu(r.bn1(r.conv1(x)))
        res=r.maxpool(res)
        res=r.layer1(res)
        res=r.layer2(res)
        res=r.layer3(res)
        res=r.layer4(res)
        res=self.compression(res)
        cn=self.cnn(x)
        #reshape res in case the l x w dimensions do not match when combining with cn
        res=nn.functional.interpolate(res,size=cn.shape[-2:])
        combined=torch.cat([res,cn],dim=1)
        depth=self.fusion(combined)
        return depth.flatten(1)