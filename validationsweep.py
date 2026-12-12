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
transform = transforms.Compose([transforms.ToTensor(),transforms.Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225])])
def convertalt(path,net):
    image = cv2.imread(path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    inputs=transform(image).to(device)
    with torch.no_grad():
        output=net(inputs.unsqueeze(0))
    return output

losses=[]

for k in ["epoch1.pt","epoch2.pt","epoch3.pt","epoch4.pt","epoch5.pt","epoch6.pt","epoch7.pt","epoch8.pt","epoch9.pt","fifthdrafthigherres.pt"]:
    net=Net().to(device)
    net.load_state_dict(torch.load("valmodels/"+k))
    filenames=pd.read_csv("Validationfiles.csv",header=None)
    paths=list(filenames[0])
    runningloss=0
    for i in paths:
        i="./data"+i[1:]
        
        j=i[:-4]+"_depth.npy"
        depths=np.load(j)
        pred=convertalt(i,net)
        pred=pred.to(device)
        labelsnp,mask=downsample_depth(depths)
        mask=torch.from_numpy(mask.reshape(1,-1)).to(device)
        labels=torch.from_numpy(labelsnp.reshape(1,-1)).float().to(device)
        loss=depth_loss(pred,labels,mask)
        runningloss+=loss
    print("loss for "+k+" is "+str((runningloss/len(paths)).item()))
    losses.append(runningloss.item()/len(paths))



    



