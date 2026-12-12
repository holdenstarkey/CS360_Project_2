import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
from functions import masked_mean, depth_loss, downsample_depth

if torch.cuda.is_available():
    device=torch.device("cuda")
else:
    device=torch.device("cpu")
print("device:")
print(device)

net=Net().to(device)
#net.load_state_dict(torch.load("/homes/hstarkey/CS360_Project_2/epoch5.pt",map_location=device))


print("network initialized")
criterion=depth_loss
optimizer=optim.AdamW([{'params':net.resnet.parameters(),"lr":0.0001},{"params":net.cnn.parameters(),"lr":0.0001},{"params":net.compression.parameters(),"lr":0.0001},{"params":net.fusion.parameters(),"lr":0.0001}],weight_decay=0.0001)
transform = transforms.Compose([transforms.ToTensor(),transforms.Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225])])
print('loading files')
filenames=pd.read_csv("Trainfiles.csv",header=None)
print("starting training")
savenum=10
for epoch in range(10):
    running_loss = 0.0
    k=0
    shuffled=list(filenames[0])
    random.shuffle(shuffled)
    if epoch!=0:
        torch.save(net.state_dict(), "epoch"+str(epoch)+".pt")
    for i in shuffled:
        i="./data"+i[1:]
        
        image = cv2.imread(i)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        inputs=transform(image)
        j=i[:-4]+"_depth.npy"
        depths=np.load(j)
        labelsnp,mask=downsample_depth(depths)

        labels=torch.from_numpy(labelsnp.reshape(1,-1)).float().to(device)
        mask=torch.from_numpy(mask.reshape(1,-1)).bool().to(device)
        inputs=inputs.to(device)
        optimizer.zero_grad()
        outputs = net(inputs.unsqueeze(0))
        loss = criterion(outputs, labels,mask)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if k % 200 == 199:
            print('[%d, %5d] loss: %.3f' %
                  (epoch + 1, k + 1, running_loss / 200))
            running_loss = 0.0
            #torch.save(net.state_dict(), "recent.pt")
        k+=1
        if k%10000==9999:
            print("Saving intermediate"+str(savenum)+".pt")
            torch.save(net.state_dict(), "intermediate"+str(savenum)+".pt")
            savenum+=1
    
print('Finished Training')
torch.save(net.state_dict(), "finalmodelstate.pt")
print("Saved")