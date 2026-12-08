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
device=torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
print("device:")
print(device)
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
        self.fusion=nn.Conv2d(448,128,kernel_size=3,padding=1)
        self.bn_fusion=nn.BatchNorm2d(128)
        self.output=nn.Conv2d(128,1,kernel_size=1)
    def forward(self,x):
        x=nn.functional.leaky_relu(self.bn1(self.conv1(x)),negative_slope=0.01)
        x=self.pool(nn.functional.leaky_relu(self.bn2(self.conv2(x)),negative_slope=0.01))
        x3=nn.functional.leaky_relu(self.bn3(self.conv3(x)),negative_slope=0.01)
        x4=self.pool(nn.functional.leaky_relu(self.bn4(self.conv4(x3)),negative_slope=0.01))
        x5=self.pool(nn.functional.leaky_relu(self.bn5(self.conv5(x4)),negative_slope=0.01))
        x6=self.pool(nn.functional.leaky_relu(self.bn6(self.conv6(x5)),negative_slope=0.01))
        size=x6.shape[-2:]
        skip3=nn.functional.adaptive_avg_pool2d(x3,size)
        skip4=nn.functional.adaptive_avg_pool2d(x4,size)
        skip5=nn.functional.adaptive_avg_pool2d(x5,size)
        x=torch.cat([skip3,skip4,skip5,x6],dim=1)
        x=nn.functional.leaky_relu(self.bn_fusion(self.fusion(x)))
        x=self.output(x)
        return x.reshape(x.shape[0],-1)
def depth_loss(pred, target):
    pred_mean = pred.mean(dim=-1, keepdim=True)
    target_mean = target.mean(dim=-1, keepdim=True)

    mean_loss = ((pred_mean - target_mean)**2).mean()

    pred_centered = pred - pred_mean
    target_centered = target - target_mean

    spatial_loss = ((pred_centered - target_centered)**2).mean()

    return mean_loss + 10 * spatial_loss
net=Net().to(device)
print("network initialized")
criterion=depth_loss
optimizer=optim.SGD(net.parameters(),lr=0.001,momentum=0.9)
print('loading files')
filenames=pd.read_csv("allfiles.csv",header=None)
print("starting training")
for epoch in range(2):

    running_loss = 0.0
    k=0
    shuffled=list(filenames[0])
    random.shuffle(shuffled)
    for i in shuffled:
        i="./data"+i[1:]
        
        image = cv2.imread(i)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        transform = transforms.Compose([transforms.ToPILImage(),transforms.ColorJitter(brightness=0.4,contrast=0.5,saturation=0.3,hue=0.05),transforms.ToTensor()])
        inputs = transform(image)
        if random.random() < 0.1:
            inputs = 1 - inputs
        _, h, w = inputs.shape

        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h),torch.linspace(-1, 1, w),indexing="ij")

        inputs = torch.cat([inputs, xx.unsqueeze(0), yy.unsqueeze(0)],dim=0)

        j=i[:-4]+"_depth.npy"
        depths=np.load(j)
        #dataset labels distances above 350 (ie. the sky) as 0. No authentic 0 measurements are made.
        depths[depths==0]=1000
        labelsnp=depths.reshape(depths.shape[0]//16,16,depths.shape[1]//16,16).mean(axis=(1,3))
        labels=torch.from_numpy(labelsnp.reshape(1,-1))
        inputs=inputs.to(device)
        labels=labels.float().to(device)
        optimizer.zero_grad()
        outputs = net(inputs.unsqueeze(0))
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if k % 100 == 99:

            print('[%d, %5d] loss: %.3f' %
                  (epoch + 1, k + 1, running_loss / 100))
            running_loss = 0.0
            torch.save(net.state_dict(), "sludge.pt")
        k+=1
    
    if epoch==0:
        torch.save(net.state_dict(), "e1firstdraft.pt")
print('Finished Training')
torch.save(net.state_dict(), "firstdraft.pt")
print("Saved")