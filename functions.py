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

transform = transforms.Compose([transforms.ToTensor()])
#This function takes in a tensor x and an identically shaped mask tensor m, and returns the average of all values in 
#x at indicies in m with a 1. If there are no indeces in m with a 1, it returns 0.
def masked_mean(x, m):
    return (torch.where(m, x, 0).sum()/ m.sum().clamp_min(1))

def convert(path,net):
    image = cv2.imread(path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    inputs=transform(image)
    with torch.no_grad():
        output=net(inputs.unsqueeze(0))
        depth_map=output.exp()
    return depth_map
def depth_loss(pred, target, mask):
    pred = pred.reshape(1, 96, 128)
    target = target.reshape(1, 96, 128)
    mask = mask.reshape(1, 96, 128).bool()

    #Rather than predicting raw depth, our model is trained to predict log depth (as done in both of our implementation references). The clamp_min prevents 0 
    #from being fed into the log (the zero values will be filtered out via the mask, so changing them doesn't cause issue) 
    target = target.clamp_min(0.000001).log()
    error = pred - target
    error = torch.where(mask, error, 0)

    #clamp_min prevents division by zero later
    count = mask.sum(dim=(1, 2)).clamp_min(1)

    #Calculate standard MSE across all pixels
    mean_squared = error.square().sum(dim=(1, 2)) / count

    #Calculate the differences between every pixel for both the prediction and true results. Then, calculate the MSE of these differences across both images.
    dx = error[:,:,1:]-error[:,:,:-1]
    dx2=dx.square()
    dy = error[:,1:,:]-error[:,:-1,:]
    dy2=dy.square()
    mask_x = mask[:,:,1:] & mask[:,:,:-1]
    mask_y = mask[:,1:,:] & mask[:,:-1,:]
    gradientmse=(0.5*masked_mean(dx2,mask_x)+0.5*masked_mean(dy2,mask_y))

    #Since the next part of the loss calculations do not take into account any position information, convert all relevant data into corresponding 1D arrays for easier access
    pred1d = pred.flatten(1)
    target1d = target.flatten(1)
    mask1d = mask.flatten(1)
    maxindex = pred1d.shape[1]

    #produce 500 random pairs of pixel indexes to compare to each other. Cuda is used here to speed up the processing/
    i = torch.randint(maxindex,(500,),device="cuda")
    j = torch.randint(maxindex,(500,),device="cuda")

    #create a tensor of the differences between each of the true pixel pair depths as well as the predicted pixel pair depths
    true_difference = target1d[:,i]-target1d[:,j]
    pred_difference = pred1d[:,i]-pred1d[:,j]

    #create a new mask filtering out the random pairs of pixels where one is an invalid measurement, or where the two pixels are on the exact same depth level 
    pair_mask = (mask1d[:,i] & mask1d[:,j]&(true_difference.abs() > 0.0))
    #This runs every pair through the function ln(1+e^(-1*real_diff_sign*pred_diff)) (see University of Michigan paper), and finds the mean of all non-masked results 
    ordinal_loss = masked_mean(torch.log(1+torch.exp(-1*true_difference.sign()*pred_difference)),pair_mask)

    return mean_squared + 2 * gradientmse + 0.1 * ordinal_loss



#This converts our 1024x768 depth map to a 128x96 depth map by averaging 8x8 regions, then  
def downsample_depth(depths):
    depths = depths.astype(np.float32)
    #The depths are typically passed in as a "flat" 3D tensor, this converts them into a 2D tensor
    if depths.ndim==3 and depths.shape[-1]==1:
        depths=depths.squeeze(-1)
    #This makes a mask of every value that is a non-zero integer (not nan or 0.0 indicating sensor error)
    valid = np.isfinite(depths) & (depths > 0)
    h,w= depths.shape
    #We want to downscale the 1024x768 image to a 128x96 image
    shape = (96, 8, 128, 8)
    #filters out invalid values (should only be the nan, as zeros are just being set to zero)
    values = np.where(valid,depths, 0)
    #convert to 128x96 by finding the mean
    sums = values.reshape(shape).sum(axis=(1, 3))
    counts = valid.reshape(shape).sum(axis=(1, 3))
    averaged = sums/np.maximum(counts, 1)
    #return a mask to exclude any 8x8 region that has no valid pixels within it
    mask = (counts>0).astype(int)

    return averaged, mask