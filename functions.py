def masked_mean(x, m):
    return (torch.where(m, x, 0).sum()/ m.sum().clamp_min(1))

def depth_loss(pred, target, mask):
    batch = pred.shape[0]
    pred = pred.reshape(batch, 96, 128)
    target = target.reshape(batch, 96, 128)
    mask = mask.reshape(batch, 96, 128).bool()
    target = target.clamp_min(0.000001).log()
    error = pred - target
    error = torch.where(mask, error, 0)

    count = mask.sum(dim=(1, 2)).clamp_min(1)

    mean_squared = error.square().sum(dim=(1, 2)) / count

    dx = error[:,:,1:]-error[:,:,:-1]
    dx2=dx.square()
    dy = error[:,1:,:]-error[:,:-1,:]
    dy2=dy.square()
    mask_x = mask[:,:,1:] & mask[:,:,:-1]
    mask_y = mask[:,1:,:] & mask[:,:-1,:]

    gradientmse=(0.5*masked_mean(dx2,mask_x)+0.5*masked_mean(dy2,mask_y))

    p = pred.flatten(1)
    t = target.flatten(1)
    m = mask.flatten(1)
    n = p.shape[1]

    i = torch.randint(n,(512,),device=p.device)
    j = torch.randint(n,(512,),device=p.device)

    true_difference = t[:,i]-t[:,j]
    pred_difference = p[:,i]-p[:,j]

    pair_mask = (m[:, i] & m[:, j] & (true_difference.abs() > 0.1))
    ranking = masked_mean(nn.functional.softplus(-true_difference.sign() * pred_difference),pair_mask)
    return mean_squared + 2 * gradientmse + 0.1 * ranking

def downsample_depth(depths):
    depths = depths.astype(np.float32)
    #The depths are typically passed in as a "flat" 3D tensor, this converts them into a 2D tensor
    if depths.ndim==3 and depths.shape[-1]==1:
        depths=depths.squeeze(-1)
    valid = np.isfinite(depths) & (depths > 0)
    h, w= depths.shape
    shape = (h // 8, 8, w // 8, 8)

    values = np.where(valid, depths, 0)

    sums = values.reshape(shape).sum(axis=(1, 3))
    counts = valid.reshape(shape).sum(axis=(1, 3))

    averaged = sums / np.maximum(counts, 1)

    mask = (counts>0).astype(int)

    return averaged, mask