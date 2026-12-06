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

import random
import cv2

def convert_scale(x,mid):
    return mid/(mid+x)

class Net(nn.Module):
    def __init__(self):
        super(Net,self).__init__()
        self.fcs=nn.ModuleList()
        self.conv1=nn.Conv2d(5,16,5,padding=2)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool=nn.MaxPool2d(2,2)
        self.conv2=nn.Conv2d(16,32,5,padding=2)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3=nn.Conv2d(32,64,5,padding=2)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4=nn.Conv2d(64,128,5,padding=2)
        self.bn4 = nn.BatchNorm2d(128)
        self.conv5=nn.Conv2d(128,128,5,padding=2)
        self.bn5 = nn.BatchNorm2d(128)
        self.conv6=nn.Conv2d(128,128,5,padding=2)
        self.bn6 = nn.BatchNorm2d(128)
        self.output=nn.Conv2d(128,1,kernel_size=1)
    def forward(self,x):
        x=nn.functional.leaky_relu(self.bn1(self.conv1(x)),negative_slope=0.01)
        x=nn.functional.leaky_relu(self.bn2(self.conv2(x)),negative_slope=0.01)
        x=self.pool(nn.functional.leaky_relu(self.bn3(self.conv3(x)),negative_slope=0.01))
        x=self.pool(nn.functional.leaky_relu(self.bn4(self.conv4(x)),negative_slope=0.01))
        x=self.pool(nn.functional.leaky_relu(self.bn5(self.conv5(x)),negative_slope=0.01))
        x=self.pool(nn.functional.leaky_relu(self.bn6(self.conv6(x)),negative_slope=0.01))
        x=self.output(x)
        return x.reshape(-1,64*48)
net=Net()
net.load_state_dict(torch.load("/homes/hstarkey/CS360_Project_2/seconddraftpartial.pt"))

image = cv2.imread("/homes/hstarkey/CS360_Project_2/data/train/indoors/scene_00004/scan_00034/00004_00034_indoors_000_000.png")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
transform = transforms.Compose([transforms.ToTensor()])
inputs = transform(image)
_, h, w = inputs.shape

yy, xx = torch.meshgrid(torch.linspace(-1, 1, h),torch.linspace(-1, 1, w),indexing="ij")

inputs = torch.cat([inputs, xx.unsqueeze(0), yy.unsqueeze(0)],dim=0)


out=net(inputs.unsqueeze(0))

mid=torch.median(out)
out=out.resize(48,64)
result=out.detach().apply_(lambda x: convert_scale(x, mid))
print(result.tolist())
transform2=transforms.ToPILImage()
img=transform2(result)
img.save("maybe3.png")