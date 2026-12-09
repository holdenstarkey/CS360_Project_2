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

import random
import cv2
device=torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
print("device:")
print(device)
class Net(nn.Module):
    def __init__(self):
        super(Net,self).__init__()
        self.resnet=resnet18(weights=ResNet18_Weights.DEFAULT)
        self.resnet.fc=nn.Identity()
        self.resnet.avgpool=nn.Identity()
        self.compression=nn.Conv2d(512,64,1)
        self.cnn=nn.Sequential(
            nn.Conv2d(3,10,5,padding=2,stride=2),
            nn.GroupNorm(2,10),
            nn.LeakyReLU(0.01),
            nn.Conv2d(10,16,5,padding=2,stride=2),
            nn.GroupNorm(4,16),
            nn.LeakyReLU(0.01),
            nn.Conv2d(16,32,5,padding=2,stride=2),
            nn.GroupNorm(8,32),
            nn.LeakyReLU(0.01),
            nn.Conv2d(32,32,5,padding=2,stride=2),
            nn.GroupNorm(8,32),
            nn.LeakyReLU(0.01)
        )
        self.fusion=nn.Sequential(
            nn.Conv2d(96,64,3,padding=1),
            nn.GroupNorm(8,64),
            nn.LeakyReLU(0.01),
            nn.Conv2d(64,32,3,padding=1),
            nn.GroupNorm(8,32),
            nn.LeakyReLU(0.01),
            nn.Conv2d(32,1,1)
        )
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
        res=nn.functional.interpolate(res,size=cn.shape[-2:],mode="bilinear",align_corners=False)
        combined=torch.cat([res,cn],dim=1)
        depth=self.fusion(combined)
        return depth.flatten(1)

def depth_loss(pred, target, mask):
    batch = pred.shape[0]

    pred = pred.reshape(batch, 48, 64)
    target = target.reshape(batch, 48, 64)
    mask = mask.reshape(batch, 48, 64).bool()

    # Ground truth in logarithmic space
    target = target.clamp_min(1e-6).log()

    # Masked mean
    def masked_mean(x, m):
        return (
            torch.where(m, x, 0).sum()
            / m.sum().clamp_min(1)
        )


    error = pred - target
    error = torch.where(mask, error, 0)

    count = mask.sum(dim=(1, 2)).clamp_min(1)

    mean_error = error.sum(dim=(1, 2)) / count
    mean_squared = error.square().sum(dim=(1, 2)) / count

    silog = (
        mean_squared - 0.85 * mean_error.square()
    ).mean()


    dx = error[:, :, 1:] - error[:, :, :-1]
    dy = error[:, 1:, :] - error[:, :-1, :]

    mask_x = mask[:, :, 1:] & mask[:, :, :-1]
    mask_y = mask[:, 1:, :] & mask[:, :-1, :]

    gradient = (
        masked_mean(dx.abs(), mask_x)
        + masked_mean(dy.abs(), mask_y)
    )


    p = pred.flatten(1)
    t = target.flatten(1)
    m = mask.flatten(1)

    n = p.shape[1]

    i = torch.randint(n, (512,), device=p.device)
    j = torch.randint(n, (512,), device=p.device)

    true_difference = t[:, i] - t[:, j]
    pred_difference = p[:, i] - p[:, j]

    pair_mask = (
        m[:, i] & m[:, j]
        & (true_difference.abs() > 0.1)
    )

    ranking = masked_mean(
        nn.functional.softplus(
            -true_difference.sign() * pred_difference
        ),
        pair_mask
    )

    return silog + 0.5 * gradient + 0.1 * ranking
def downsample_depth(depths):
    depths = depths.astype(np.float32)
    if depths.ndim==3 and depths.shape[-1]==1:
        depths=depths.squeeze(-1)
    valid = np.isfinite(depths) & (depths > 0)
    h, w= depths.shape
    shape = (h // 16, 16, w // 16, 16)

    values = np.where(valid, depths, 0)

    sums = values.reshape(shape).sum(axis=(1, 3))
    counts = valid.reshape(shape).sum(axis=(1, 3))

    averaged = sums / np.maximum(counts, 1)

    mask = counts > 0

    return averaged, mask
net=Net().to(device)



print("network initialized")
criterion=depth_loss
optimizer=optim.AdamW([{'params':net.resnet.parameters(),"lr":0.00001},{"params":net.cnn.parameters(),"lr":.0005},{"params":net.compression.parameters(),"lr":.0005},{"params":net.fusion.parameters(),"lr":.0005}],weight_decay=0.0001)
transform = transforms.Compose([transforms.ToPILImage(),transforms.ColorJitter(brightness=0.4,contrast=0.5,saturation=0.3,hue=0.05),transforms.ToTensor(),transforms.Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225])])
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
        if k % 100 == 99:

            print('[%d, %5d] loss: %.3f' %
                  (epoch + 1, k + 1, running_loss / 100))
            running_loss = 0.0
            torch.save(net.state_dict(), "sludge.pt")
        k+=1
    
    if epoch==0:
        torch.save(net.state_dict(), "e1fifthdraft.pt")
print('Finished Training')
torch.save(net.state_dict(), "fifthdraft.pt")
print("Saved")