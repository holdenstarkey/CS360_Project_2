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
def depth_loss(pred, target):
    pred = pred.reshape(-1, 48, 64)
    target = target.reshape(-1, 48, 64)

    mse = nn.functional.mse_loss(pred, target)

    pred_dx = pred[:, :, 1:] - pred[:, :, :-1]
    pred_dy = pred[:, 1:, :] - pred[:, :-1, :]

    target_dx = target[:, :, 1:] - target[:, :, :-1]
    target_dy = target[:, 1:, :] - target[:, :-1, :]

    gradient_loss = (nn.functional.mse_loss(pred_dx, target_dx)
        + nn.functional.mse_loss(pred_dy, target_dy))

    return mse + gradient_loss
net=Net()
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
        transform = transforms.Compose([transforms.ToTensor()])
        inputs = transform(image)
        _, h, w = inputs.shape

        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h),torch.linspace(-1, 1, w),indexing="ij")

        inputs = torch.cat([inputs, xx.unsqueeze(0), yy.unsqueeze(0)],dim=0)

        j=i[:-4]+"_depth.npy"
        depths=np.load(j)
        labelsnp=depths.reshape(depths.shape[0]//16,16,depths.shape[1]//16,16).mean(axis=(1,3))
        labels=torch.from_numpy(labelsnp.reshape(1,-1))
        optimizer.zero_grad()
        outputs = net(inputs.unsqueeze(0))
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if k % 50 == 49:

            print('[%d, %5d] loss: %.3f' %
                  (epoch + 1, k + 1, running_loss / 50))
            running_loss = 0.0
            torch.save(net.state_dict(), "sludge.pt")
        k+=1
    
    if epoch==0:
        torch.save(net.state_dict(), "e1firstdraft.pt")
print('Finished Training')
torch.save(net.state_dict(), "firstdraft.pt")
print("Saved")