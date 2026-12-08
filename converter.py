import numpy as np
import torch
from torch import nn
import torchvision.transforms as transforms
from PIL import Image
import cv2
import os

model_path = "e1thirddraft.pt"
image_path = "data/val/indoors/scene_00019/scan_00183/00019_00183_indoors_000_010.png"
output_path = "comparison.png"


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


def depth_to_image(depths,mid):
    depths=np.clip(depths,0,None)
    values=mid/(mid+depths)
    values[depths==0]=0
    return Image.fromarray((values*255).astype(np.uint8))


net=Net()
net.load_state_dict(torch.load(model_path,map_location="cpu"))
net.eval()

image = cv2.imread(image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = cv2.resize(image,(1024,768))
transform = transforms.Compose([transforms.ToTensor()])
inputs = transform(image)
_, h, w = inputs.shape
yy, xx = torch.meshgrid(torch.linspace(-1, 1, h),torch.linspace(-1, 1, w),indexing="ij")
inputs = torch.cat([inputs, xx.unsqueeze(0), yy.unsqueeze(0)],dim=0)

with torch.no_grad():
    out=net(inputs.unsqueeze(0))
prediction=out.reshape(48,64).numpy()

pictures=[Image.fromarray(image)]
mid=np.median(prediction)
depth_path=image_path[:-4]+"_depth.npy"
if os.path.exists(depth_path):
    real=np.load(depth_path).reshape(768,1024)
    mid=np.median(real[real>0])
    pictures.append(depth_to_image(real,mid))
pictures.append(depth_to_image(prediction,mid).resize((1024,768),Image.NEAREST))

result=Image.new("RGB",(1024*len(pictures),768))
for i in range(len(pictures)):
    result.paste(pictures[i].convert("RGB"),(1024*i,0))
result.save(output_path)
print("saved",output_path)
