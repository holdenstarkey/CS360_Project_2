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

import cv2

class Net(nn.Module):
    fcs=[]
    def __init__(self):
        super(Net,self).__init__()
        self.conv1=nn.Conv2d(3,5,5,padding=2)
        self.pool=nn.MaxPool2d(2,2)
        self.conv2=nn.Conv2d(5,7,5,padding=2)
        self.conv3=nn.Conv2d(7,10,5,padding=2)
        self.conv4=nn.Conv2d(10,13,5,padding=2)
        self.conv5=nn.Conv2d(13,16,5,padding=2)
        self.fcs.append(nn.Linear(16*64*48,14*64*48))
        print("got here2")
        self.fcs.append(nn.Linear(14*64*48,10*64*48))
        print("got here3")
        self.fcs.append(nn.Linear(10*64*48,7*64*48))
        print("got here4")
        self.fcs.append(nn.Linear(7*64*48,4*64*48))
        print("got here5")
        self.fcs.append(nn.Linear(4*64*48,2*64*48))
        self.fcs.append(nn.Linear(2*64*48,64*48))
        print("finished")    
    def forward(self,x):
        x=nn.functional.relu(self.conv1(x))
        x=self.pool(nn.functional.relu(self.conv2(x)))
        x=self.pool(nn.functional.relu(self.conv3(x)))
        x=self.pool(nn.functional.relu(self.conv4(x)))
        x=self.pool(nn.functional.relu(self.conv5(x)))
        x=x.view(-1,16*48*64)
        for fc in self.fcs[:-1]:
            x=nn.functional.relu(fc(x))
        x=self.fcs[-1](x)
        return x
net=Net()
print("network initialized")
criterion=nn.MSELoss()
optimizer=optim.SGD(net.parameters(),lr=0.001,momentum=0.9)
print('loading files')
filenames=pd.read_csv("filelist/train_indoors.csv",header=None)
print("starting training")
for epoch in range(2):

    running_loss = 0.0
    for i in filenames[0]:
        i="./data"+i[1:]
        image = cv2.imread(i)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        transform = transforms.Compose([transforms.ToTensor()])
        inputs = transform(image)
        j=i[:-4]+"_depth.npy"
        depths=np.load(j)
        labelsnp=depths.reshape((depths.shape[0]//16,2,depths.shape[1]//16,-1)).mean(axis=3).mean(1)
        labels=torch.from_numpy(labelsnp.reshape(1,-1))
        optimizer.zero_grad()

        outputs = net(inputs)
        print(labels.shape)
        loss = criterion(outputs, labels)
        print(loss)
        loss.backward()
        print('got here in training2')
        optimizer.step()
        print('got here in training3')
        running_loss += loss.item()
        if i % 10 == 9:

            print('[%d, %5d] loss: %.3f' %
                  (epoch + 1, i + 1, running_loss / 10))
            running_loss = 0.0

print('Finished Training')