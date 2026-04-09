import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal
from icecream import ic
import numpy as np


class U_Network(nn.Module):
    def __init__(self, dim, enc_nf, dec_nf,struct, bn=None, full_size=True):
        super(U_Network, self).__init__()
        self.bn = bn
        self.dim = dim
        self.enc_nf = enc_nf
        self.full_size = full_size
        self.full_size = full_size
        self.vm2 = len(dec_nf) == 7
        # Encoder functions
        self.enc = nn.ModuleList()
        self.enc.append(self.conv_block(dim, 2, enc_nf[0], kernel_size=struct[0][0], stride=struct[0][1],padding=struct[0][2], batchnorm=bn))
        self.enc.append(self.conv_block(dim, enc_nf[0], enc_nf[1],kernel_size=struct[1][0], stride=struct[1][1],padding=struct[1][2], batchnorm=bn))
        self.enc.append(self.conv_block(dim, enc_nf[1], enc_nf[2], kernel_size=struct[2][0], stride=struct[2][1],padding=struct[2][2], batchnorm=bn))
        self.enc.append(self.conv_block(dim, enc_nf[2], enc_nf[3], kernel_size=struct[3][0], stride=struct[3][1],padding=struct[3][2], batchnorm=bn))
        
        # for i in range(len(enc_nf)):
        #     prev_nf = 2 if i == 0 else enc_nf[i - 1]
        #     self.enc.append(self.conv_block(dim, prev_nf, enc_nf[i], 31, 2,padding=1, batchnorm=bn))
        # Decoder functions
        self.dec = nn.ModuleList()
        self.dec.append(self.conv_block(dim, enc_nf[-1], dec_nf[0],kernel_size=struct[4][0], stride=struct[4][1],padding=struct[4][2],batchnorm=bn))  # 1
        self.dec.append(self.conv_block(dim, dec_nf[0] * 2, dec_nf[1],kernel_size=struct[5][0], stride=struct[5][1],padding=struct[5][2], batchnorm=bn))  # 2
        self.dec.append(self.conv_block(dim, dec_nf[1] * 2, dec_nf[2], kernel_size=struct[6][0], stride=struct[6][1],padding=struct[6][2],batchnorm=bn))  # 3
        self.dec.append(self.conv_block(dim, dec_nf[2] + enc_nf[0], dec_nf[3], kernel_size=struct[7][0], stride=struct[7][1],padding=struct[7][2],batchnorm=bn))  # 4
        self.dec.append(self.conv_block(dim, dec_nf[3], dec_nf[4],kernel_size=struct[8][0], stride=struct[8][1],padding=struct[8][2], batchnorm=bn))  # 5

        if self.full_size:
            self.dec.append(self.conv_block(dim, dec_nf[4] + 2, dec_nf[5], batchnorm=bn))
        if self.vm2:
            self.vm2_conv = self.conv_block(dim, dec_nf[5], dec_nf[6], batchnorm=bn)
        self.upsample = nn.Upsample(scale_factor=2, mode='bicubic')

        # One conv to get the flow field
        conv_fn = getattr(nn, 'Conv%dd' % dim)
        self.flow = conv_fn(dec_nf[-1], dim, kernel_size=3, padding=1)
        # Make flow weights + bias small. Not sure this is necessary.
        nd = Normal(0, 1e-5)
        self.flow.weight = nn.Parameter(nd.sample(self.flow.weight.shape))
        self.flow.bias = nn.Parameter(torch.zeros(self.flow.bias.shape))
        self.batch_norm = getattr(nn, "BatchNorm{0}d".format(dim))(3)

    def conv_block(self, dim, in_channels, out_channels, kernel_size=3, stride=1, padding=1, batchnorm=False):
        conv_fn = getattr(nn, "Conv{0}d".format(dim))
        bn_fn = getattr(nn, "BatchNorm{0}d".format(dim))
        if batchnorm:
            layer = nn.Sequential(
                conv_fn(in_channels, out_channels, kernel_size, stride=stride, padding=padding),
                bn_fn(out_channels),
                nn.LeakyReLU(0.2))
        else:
            layer = nn.Sequential(
                conv_fn(in_channels, out_channels, kernel_size, stride=stride, padding=padding),
                nn.LeakyReLU(0.2))
        return layer

    def forward(self, src, tgt):
        x = torch.cat([src, tgt], dim=1)
        # Get encoder activations
        x_enc = [x]
        # 遍历所有层，每个层把输入放进去，得到输出，再放到下一层
        for i, l in enumerate(self.enc):

            x = l(x_enc[-1])
            x_enc.append(x)
        # Three conv + upsample + concatenate series 
        # 将x编码层的最后一层输出放入到解码层的输入y中
        # 循环中将对应层进行拼接cat
        y = x_enc[-1]
        # for i in range(len(x_enc)):
        #     ic(x_enc[i].shape)
        # ic(x_enc[-2].shape)
        for i in range(3):
            y = self.dec[i](y)
            y = self.upsample(y)
            # ic(y.shape)
            y = torch.cat([y, x_enc[-(i + 2)]], dim=1)
        # Two convs at full_size/2 res
        y = self.dec[3](y)
        y = self.dec[4](y)
        # Upsample to full res, concatenate and conv
        if self.full_size:
            y = self.upsample(y)
            y = torch.cat([y, x_enc[0]], dim=1)
            y = self.dec[5](y)
        # Extra conv for vm2
        if self.vm2:
            y = self.vm2_conv(y)
        flow = self.flow(y)
        if self.bn:
            flow = self.batch_norm(flow)
        return flow


class SpatialTransformer(nn.Module):
    # STN = SpatialTransformer(vol_size).to(device)size由传入数据的维度决定
    def __init__(self, size, mode='bilinear'):
        super(SpatialTransformer, self).__init__()
        # Create sampling grid
        vectors = [torch.arange(0, s) for s in size]
        grids = torch.meshgrid(vectors)
        # 把多个2维的张量凑成一个3维的张量；多个3维的凑成一个4维的张量…以此类推，也就是在增加新的维度进行堆叠
        grid = torch.stack(grids)  # [2,1024,1024]
        grid = torch.unsqueeze(grid, 0)  # 增加batchsize到维度中[batchsize,2,1024,1024]
        grid = grid.type(torch.FloatTensor)
        # grid [1,2,1024,1024]
        self.register_buffer('grid', grid)
        print("进入STN网络")
        self.mode = mode

    def forward(self, src, flow):
        # new_locs shape [batchsize,2,1024,1024]
        new_locs = self.grid + flow
        # shape:[1024,1024]
        shape = flow.shape[2:]
        # for i in range(1024):
        #     new_locs[:,0,i,:] = 0
        # np.savetxt("result_0.csv",new_locs[0,:,:,0].cpu().detach().numpy())
        # np.savetxt("result_1.csv",new_locs[0,:,:,1].cpu().detach().numpy())
        # Need to normalize grid values to [-1, 1] for resampler
        # 将new_loction 归一化到[-1,1]之间，方便后面的重采样
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)
        
        if len(shape) == 2:
            # [1,2,1024,1024]=> [1,1024,1024,2]
            new_locs = new_locs.permute(0, 2, 3, 1)
            # np.savetxt("result_0.csv",new_locs[0,:,:,0].cpu().detach().numpy())
            # np.savetxt("result_1.csv",new_locs[0,:,:,1].cpu().detach().numpy())
            # (x,y)->(y,x)维度调换
            new_locs = new_locs[..., [1, 0]]
            # np.savetxt("result_2.csv",new_locs[0,:,:,1].cpu().detach().numpy())
        elif len(shape) == 3:
            # print("维度为3")
            new_locs = new_locs.permute(0, 2, 3, 4, 1)
            new_locs = new_locs[..., [2, 1, 0]]

        return F.grid_sample(src, new_locs, mode=self.mode)

class VoxelNet(nn.Module):
    def __init__(self,l1,l2,l3,l4,size):
        super(VoxelNet, self).__init__()
        self.unet = U_Network(l1,l2,l3,struct=size)
        self.STN = SpatialTransformer(l4)
    def forward(self,src,fixed):
        transform = self.unet(src,fixed)
        x = self.STN(src,transform) 
        return x
    def getUnet(self):
        return self.unet
    def calSTN(self,a1,a2):
        return self.STN(a1,a2)
    def calUnet(self,b1,b2):
        return self.unet(b1,b2)



# def cal(input,kernel,stride):
#     input = (input - kernel+2)/
if __name__ == "__main__":
    U_Network_Struct = {
        "PixelMorph31": [[31, 2, 15], [29, 2, 14], [27, 2, 13], [13, 2, 6], [13, 1, 6], [27, 1, 13], [29, 1, 14],
                         [31, 1, 15], [31, 1, 15]],
        "PixelMorph25": [[25, 2, 12], [25, 2, 12], [25, 2, 12], [13, 2, 6], [13, 1, 6], [25, 1, 12], [25, 1, 12],
                         [25, 1, 12], [25, 1, 12]],
        "PixelMorph13": [[13, 2, 6], [13, 2, 6], [13, 2, 6], [13, 2, 6], [13, 1, 6], [13, 1, 6], [13, 1, 6], [13, 1, 6],
                         [13, 1, 6]],
        "PixelMorph7": [[7, 2, 3], [7, 2, 3], [7, 2, 3], [7, 2, 3], [7, 1, 3], [7, 1, 3], [7, 1, 3], [7, 1, 3],
                        [7, 1, 3]],
        "PixelMorph3": [[3, 2, 1], [3, 2, 1], [3, 2, 1], [3, 2, 1], [3, 1, 1], [3, 1, 1], [3, 1, 1], [3, 1, 1],
                        [3, 1, 1]]}
    nf_enc = [16, 32, 32, 32]
    nf_dec = [32, 32, 32, 32, 32, 16, 16]
    model = VoxelNet(2, nf_enc, nf_dec, (1024,1024), U_Network_Struct["PixelMorph13"])
    ic(model)
    