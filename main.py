# from __future__ import print_function

import os
import glob
import time
import yaml
import torch
import warnings
import argparse
import numpy as np

from tqdm import tqdm
from network.loss import Loss
from network.skip import skip
from util.logger import Logger
from util.common_utils import *
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.tensorboard import SummaryWriter
from util.dataset import Lytro, Real_MFF, MFI_WHU, Lytro3
from model import VoxelNet
from network.losses import gradient_loss,mse_loss,ncc_loss
warnings.filterwarnings("ignore")

U_Network_Struct = {"PixelMorph31":[[31,2,15],[29,2,14],[27,2,13],[13,2,6],[13,1,6],[27,1,13],[29,1,14],[31,1,15],[31,1,15]],
                    "PixelMorph25":[[25,2,12],[25,2,12],[25,2,12],[13,2,6],[13,1,6],[25,1,12],[25,1,12],[25,1,12],[25,1,12]],
                    "PixelMorph13":[[13,2,6],[13,2,6],[13,2,6],[13,2,6],[13,1,6],[13,1,6],[13,1,6],[13,1,6],[13,1,6]],
                    "PixelMorph7":[[7,2,3],[7,2,3],[7,2,3],[7,2,3],[7,1,3],[7,1,3],[7,1,3],[7,1,3],[7,1,3]],
                    "PixelMorph3":[[3,2,1],[3,2,1],[3,2,1],[3,2,1],[3,1,1],[3,1,1],[3,1,1],[3,1,1],[3,1,1]]}

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device("cpu")

def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='./config/test.yaml')
    parser.add_argument('--override', default=None,
                        help='Comma-separated key=value pairs to override config, e.g. "alpha=0.5,diff_threshold=10"')
    args = parser.parse_args()
    return args

def load_weights_if_exists(netx, netm, config, img_name, device):
    """尝试加载已保存的权重"""
    weights_dir = os.path.join(config['save_path'], config['experiment_name'], 'weights')
    os.makedirs(weights_dir, exist_ok=True)
    
    netx_path = os.path.join(weights_dir, f'{img_name}_netx.pth')
    netm_paths = [os.path.join(weights_dir, f'{img_name}_netm_{i}.pth') for i in range(config['num_source'])]

    if os.path.exists(netx_path):
        netx.load_state_dict(torch.load(netx_path, map_location=device))
        print(f"Loaded netx weights from {netx_path}")
    else:
        print(f"No weights found for netx at {netx_path}, using random initialization")

    for i, path in enumerate(netm_paths):
        if os.path.exists(path):
            netm[i].load_state_dict(torch.load(path, map_location=device))
            print(f"Loaded netm[{i}] weights from {path}")
        else:
            print(f"No weights found for netm[{i}] at {path}, using random initialization")
def flow_to_color(flow, max_flow=None):
    """
    Converts flow to color representation for visualization
    Args:
        flow: optical flow field of shape [H, W, 2]
        max_flow: maximum flow magnitude for normalization (optional)
    Returns:
        flow_color: color representation of the flow field [H, W, 3]
    """
    import numpy as np
    
    # Use matplotlib for the color wheel
    try:
        import matplotlib.pyplot as plt
        import matplotlib.colors as colors
    except ImportError:
        # Fall back to a simpler method if matplotlib is not available
        return flow_to_color_simple(flow, max_flow)
    
    H, W, _ = flow.shape
    
    # Calculate flow magnitude and direction
    magnitude = np.sqrt(np.sum(flow**2, axis=2))
    angle = np.arctan2(flow[..., 1], flow[..., 0])
    
    # Normalize
    if max_flow is None:
        max_flow = np.max(magnitude) if np.max(magnitude) > 0 else 1
    
    normalized_magnitude = np.minimum(1, magnitude / max_flow)
    
    # Map angle to hue and magnitude to value
    hsv = np.zeros((H, W, 3), dtype=np.float32)
    
    # Hue (0-1) is determined by angle (0-2pi)
    hsv[..., 0] = (angle + np.pi) / (2 * np.pi)
    
    # Saturation is always 1
    hsv[..., 1] = 1.0
    
    # Value (0-1) is determined by normalized magnitude
    hsv[..., 2] = normalized_magnitude
    
    # Convert HSV to RGB
    flow_color = colors.hsv_to_rgb(hsv)
    
    # Convert to uint8
    flow_color = (flow_color * 255).astype(np.uint8)
    
    return flow_color

def flow_to_color_simple(flow, max_flow=None):
    """
    Simple alternative to flow_to_color that doesn't require matplotlib
    """
    import numpy as np
    
    H, W, _ = flow.shape
    
    # Calculate flow magnitude and direction
    mag = np.sqrt(np.sum(flow**2, axis=2))
    ang = np.arctan2(flow[..., 1], flow[..., 0]) + np.pi
    
    # Normalize
    if max_flow is None:
        max_flow = np.max(mag) if np.max(mag) > 0 else 1
    
    mag = np.minimum(1, mag / max_flow)
    
    # Map angle to RGB using simple trigonometric functions
    ang_normalized = ang / (2 * np.pi)
    
    # Basic RGB color wheel
    r = np.maximum(0, np.minimum(1, 1.5 * np.abs(ang_normalized - 1/3) - 0.5))
    g = np.maximum(0, np.minimum(1, 1.5 * np.abs(ang_normalized - 2/3) - 0.5))
    b = np.maximum(0, np.minimum(1, 1.5 * np.abs(ang_normalized - 0) - 0.5))
    
    # Adjust brightness by magnitude
    r = r * mag
    g = g * mag
    b = b * mag
    
    flow_color = np.stack([r, g, b], axis=2)
    flow_color = (flow_color * 255).astype(np.uint8)
    
    return flow_color
def save_weights(netx, netm, config, img_name):
    """保存网络权重到本地"""
    weights_dir = os.path.join(config['save_path'], config['experiment_name'], 'weights')
    os.makedirs(weights_dir, exist_ok=True)
    
    netx_path = os.path.join(weights_dir, f'{img_name}_netx.pth')
    torch.save(netx.state_dict(), netx_path)
    print(f"Saved netx weights to {netx_path}")

    for i, net in enumerate(netm):
        netm_path = os.path.join(weights_dir, f'{img_name}_netm_{i}.pth')
        torch.save(net.state_dict(), netm_path)
        print(f"Saved netm[{i}] weights to {netm_path}")

def compute_difference_map(y1, y2, threshold=1, diff_mode='absolute', threshold_mode='binary'):
    y1_255 = y1 * 255.0
    y2_255 = y2 * 255.0
    if diff_mode == 'absolute':
        diff = torch.abs(y1_255 - y2_255)
    elif diff_mode == 'signed':
        diff = (y1_255 - y2_255 + 255.0) / 2.0
    elif diff_mode == 'squared':
        diff = (y1_255 - y2_255) ** 2 / 255.0
    else:
        raise ValueError(f"Unknown diff_mode: {diff_mode}")
    if diff.shape[1] > 1:
        diff = torch.mean(diff, dim=1, keepdim=True)
    if threshold > 0 and threshold_mode == 'binary':
        diff = torch.where(diff >= threshold,
                           torch.tensor(255.0, device=diff.device),
                           torch.tensor(0.0, device=diff.device))
    return torch.clamp(diff, 0, 255)


def create_enhanced_noise_input(noise_input, difference_map, concat_mode='channel'):
    if concat_mode == 'channel':
        diff_normalized = difference_map / 255.0
        return torch.cat([noise_input, diff_normalized], dim=1)
    elif concat_mode == 'add':
        diff_normalized = difference_map / 255.0
        if noise_input.shape[1] > 1:
            diff_normalized = diff_normalized.repeat(1, noise_input.shape[1], 1, 1)
        return torch.clamp(noise_input + diff_normalized, 0, 1)
    elif concat_mode == 'multiply':
        diff_mask = (difference_map > 0).float()
        if noise_input.shape[1] > 1:
            diff_mask = diff_mask.repeat(1, noise_input.shape[1], 1, 1)
        return noise_input * (1.0 + diff_mask * 0.5)
    else:
        raise ValueError(f"Unknown concat_mode: {concat_mode}")


def main(config, log, writer):
    ##################################################### dataset ######################################################

    if config['dataset'] == 'Lytro':
        test_set = Lytro(config['data_path'])
    elif config['dataset'] == 'Real-MFF':
        test_set = Real_MFF(config['data_path'])
    elif config['dataset'] == 'MFI-WHU':
        test_set = MFI_WHU(config['data_path'])
    elif config['dataset'] == 'Lytro3':
        test_set = Lytro3(config['data_path'])
    else:
        raise NotImplementedError

    loader = DataLoader(test_set, batch_size=1, shuffle=False)
    loss = Loss(config, device)

    for (y1, y2, cr, cb, img_name) in loader:
        y1,y2 = y1.to(device), y2.to(device)
        img_name = img_name[0]
        log.logger.info(img_name)
        y_list = [i.to(device) for i in [y1, y2]]

        n, c, h, w = y1.shape
        config['img_size'][0] = h
        config['img_size'][1] = w

        t_img_start = time.time()

        ################################################## difference map ##############################################

        diff_threshold = config.get('diff_threshold', 25)
        diff_mode = config.get('diff_mode', 'absolute')
        concat_mode = config.get('concat_mode', 'multiply')
        if config.get('use_diff_map', True):
            difference_map = compute_difference_map(y1.to(device), y2.to(device),
                                                    threshold=diff_threshold,
                                                    diff_mode=diff_mode)
        else:
            difference_map = torch.zeros(1, 1, h, w).to(device)

        ################################################## network #####################################################

        net_inputx = torch.cat(y_list, dim=1).to(device)
        
        ### 网络结构的配置
        nf_enc = [16, 32, 32, 32]
        nf_dec = [32, 32, 32, 32, 8, 8]
        # nf_dec = [32, 32, 32, 32, 32, 16, 16]
        ## registration network ##
        netr = VoxelNet(2,nf_enc,nf_dec,config['img_size'],U_Network_Struct['PixelMorph3']).to(device)
        
        ## fusion network ##
        netx = skip(config['input_channelx'], 1,
                    channels=[128, 128, 128, 128, 128],
                    channels_skip=16,
                    upsample_mode='bilinear',
                    attention_mode=config['attention'],
                    need_bias=False, pad=config['pad'], act_fun='LeakyReLU', scales=config['scales']).to(device)

        ## focus map estimation network ##
        actual_input_channelm = config['input_channelm'] + 1 if concat_mode == 'channel' else config['input_channelm']
        net_inputm = []
        netm = []
        for i in range(config['num_source']):
            noise_input = get_noise(spatial_size=config['img_size'],
                                    input_channel=config['input_channelm'],
                                    input_type=config['input_typem']).to(device)
            net_inputm.append(create_enhanced_noise_input(noise_input, difference_map, concat_mode))
            netm.append(skip(actual_input_channelm, 1,
                             channels=[128, 128, 128],
                             channels_skip=16,
                             upsample_mode='bilinear',
                             attention_mode=config['attention'],
                             need_bias=False, pad=config['pad'], act_fun='LeakyReLU', scales=config['scales']).to(device))

        # 加载已保存的权重（如果存在）
        load_weights_if_exists(netx, netm, config, img_name, device)
        
        # 也尝试加载配准网络的权重
        registration_weights_dir = os.path.join(config['save_path'], config['experiment_name'], 'weights')
        registration_path = os.path.join(registration_weights_dir, f'{img_name}_netr.pth')
        if os.path.exists(registration_path):
            netr.load_state_dict(torch.load(registration_path, map_location=device))
            print(f"Loaded registration network weights from {registration_path}")
        else:
            print(f"No weights found for registration network at {registration_path}, using random initialization")

        ############################################### optimizer ######################################################
        ## optimizer for registration network ##
        opt = torch.optim.Adam(netr.getUnet().parameters(), lr=config['reg_lr'])
        grad_loss_fn = gradient_loss
        sim_loss_fn = ncc_loss
        alpha = config['alpha_reg']
        
        ## optimizer for fusion and focus map estimation network ##
        netr_params = sum([param.nelement() for param in netr.parameters()])
        netx_params = sum([param.nelement() for param in netx.parameters()])
        netm_params = sum([sum([param.nelement() for param in netm[i].parameters()]) for i in range(config['num_source'])])
        total_parameters = netr_params + netx_params + netm_params

        parameters = [{'params': netx.parameters()}, {'params': net_inputx}]
        for i in range(config['num_source']):
            parameters.extend([{'params': netm[i].parameters()}, {'params': net_inputm[i]}])

        optimizer = torch.optim.Adam(parameters, lr=config['lr'])

        log.logger.info("Parameters — netr: %.2fM | netx: %.2fM | netm(x%d): %.2fM | total: %.2fM" % (
            netr_params / 1e6, netx_params / 1e6, config['num_source'], netm_params / 1e6, total_parameters / 1e6))

        scheduler = MultiStepLR(optimizer, milestones=[200, 400, 800], gamma=0.5)

        net_input_savedx = net_inputx.detach().clone()
        noisex = net_inputx.detach().clone()
        net_input_savedm = []
        noisem = []
        max_map = torch.zeros_like(y_list[-1], device=device)
        for i in range(config['num_source']):
            net_input_savedm.append(net_inputm[i].detach().clone())
            noisem.append(torch.randn_like(net_inputm[i]))
            max_map = torch.max(torch.abs(blur_2th(y_list[i].to(device))), max_map)

        score_map = []
        for i in range(config['num_source']):
            score_map.append(1 - torch.sign(max_map - torch.abs(blur_2th(y_list[i].to(device)))))

        ################################################ start iteration ###############################################
        ## image registration iteration ##
        registered_image = None  # 初始化注册后的图像变量
        flow_m2f = None  # 初始化位移场变量

        if config.get('use_registration', True):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            t_reg_start = time.time()
            for step in tqdm(range(config['reg_num_iter'])):
                opt.zero_grad()

                # 1: moving 2: fixed
                flow_m2f = netr.calUnet(y1, y2)

                m2f = netr.calSTN(y1, flow_m2f)  # 配准后的浮动图像
                sim_loss = sim_loss_fn(m2f, y2)
                grad_loss = grad_loss_fn(flow_m2f)
                total_loss = sim_loss + alpha * grad_loss
                total_loss.backward()
                opt.step()

                # 记录配准过程中的损失到tensorboard
                writer.add_scalar(img_name + "/reg_sim_loss", sim_loss.item(), step)
                writer.add_scalar(img_name + "/reg_grad_loss", grad_loss.item(), step)
                writer.add_scalar(img_name + "/reg_total_loss", total_loss.item(), step)

                # 每隔一定步数保存配准中间结果
                if (step + 1) % config.get('reg_save_freq', config['save_freq']) == 0:
                    with torch.no_grad():
                        # 保存配准后的浮动图像
                        save_path_reg = os.path.join(config['save_path']+config['experiment_name'],
                                                     '%s_%d_registered.png' % (img_name, step))
                        reg_np = np.uint8(255 * torch_to_np(m2f).squeeze())
                        reg_np = cv2.merge([reg_np, cr[0].squeeze().numpy(), cb[0].squeeze().numpy()])
                        reg_np = cv2.cvtColor(reg_np, cv2.COLOR_YCrCb2BGR)
                        cv2.imwrite(save_path_reg, reg_np)

                        # 保存位移场可视化
                        flow_vis = flow_to_color(torch_to_np(flow_m2f).squeeze().transpose(1, 2, 0))
                        save_path_flow = os.path.join(config['save_path']+config['experiment_name'],
                                                     '%s_%d_flow.png' % (img_name, step))
                        cv2.imwrite(save_path_flow, flow_vis)

            # 保存最终的配准网络权重
            registration_weights_dir = os.path.join(config['save_path'], config['experiment_name'], 'weights')
            os.makedirs(registration_weights_dir, exist_ok=True)
            registration_path = os.path.join(registration_weights_dir, f'{img_name}_netr.pth')
            torch.save(netr.state_dict(), registration_path)
            print(f"Saved registration network weights to {registration_path}")

            # 获取最终配准后的图像，用于后续融合
            with torch.no_grad():
                registered_image = netr.calSTN(y1, flow_m2f)

            # 更新y_list，将原始的y1替换为配准后的图像
            y_list[0] = registered_image

            # 更新net_inputx为配准后的图像和固定图像的拼接
            net_inputx = torch.cat(y_list, dim=1).to(device)
            net_input_savedx = net_inputx.detach().clone()
            noisex = net_inputx.detach().clone()

            t_reg_end = time.time()
            reg_mem = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0
            log.logger.info("Registration done: %.1fs | peak mem: %.2fGB" % (t_reg_end - t_reg_start, reg_mem))

            # 配准后重新计算差异图（使用配准后的图像）
            if config.get('use_diff_map', True):
                difference_map = compute_difference_map(registered_image.detach(), y2.to(device),
                                                        threshold=diff_threshold,
                                                        diff_mode=diff_mode)
                for i in range(config['num_source']):
                    noise_input = get_noise(spatial_size=config['img_size'],
                                            input_channel=config['input_channelm'],
                                            input_type=config['input_typem']).to(device)
                    net_inputm[i] = create_enhanced_noise_input(noise_input, difference_map, concat_mode)
                    net_input_savedm[i] = net_inputm[i].detach().clone()
                    noisem[i] = torch.randn_like(net_inputm[i])
        else:
            # 跳过配准，直接使用原始图像
            registered_image = y1
            t_reg_start = time.time()
            t_reg_end = t_reg_start
            reg_mem = 0
            log.logger.info("Registration skipped (use_registration=False)")

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t_fusion_start = time.time()
        ## image fusion and focus map estimation iteration ##
        for step in tqdm(range(config['num_iter'])):
            optimizer.zero_grad()

            if config['reg_noise_std'] > 0:
                net_inputx = net_input_savedx + (noisex.normal_() * config['reg_noise_std'])
                for i in range(config['num_source']):
                    net_inputm[i] = net_input_savedm[i] + (noisem[i].normal_() * config['reg_noise_std'])

            out_x = netx(net_inputx)
            out_x = [F.interpolate(i, size=config['img_size'], mode='bilinear', align_corners=False) for i in out_x]
            out_m = []
            for i in range(config['num_source']):
                out_m.append(netm[i](net_inputm[i]))
                out_m[i] = [F.interpolate(j, size=config['img_size'], mode='bilinear', align_corners=False) for j in out_m[i]]

            losses = loss(out_x, out_m, y_list, score_map, step)
            losses['total_loss'].backward()
            optimizer.step()

            writer.add_scalar(img_name + "/loss_recon", losses['recon_loss'], step)
            writer.add_scalar(img_name + "/loss_prior", losses['prior_loss'], step)
            writer.add_scalar(img_name + "/loss_total", losses['total_loss'], step)
            if step % config['percep_freq'] == 0:
                writer.add_scalar(img_name + "/loss_percep", losses['percep_loss'], step)

            scheduler.step(step)

            ############################################### saving #####################################################

            if (step + 1) % config['save_freq'] == 0:
                with torch.no_grad():
                    save_path_x = os.path.join(config['save_path']+config['experiment_name'], '%s_%d_x.png' % (img_name, step))
                    out_x_np = np.uint8(255 * torch_to_np(out_x[0]).squeeze())
                    out_x_np = cv2.merge([out_x_np, cr[0].squeeze().numpy(), cb[0].squeeze().numpy()])
                    out_x_np = cv2.cvtColor(out_x_np, cv2.COLOR_YCrCb2BGR)
                    cv2.imwrite(save_path_x, out_x_np)

                    for i in range(config['num_source']):
                        save_path_m = os.path.join(config['save_path']+config['experiment_name'],
                                                   '%s_%d_m%d.png' % (img_name, step, i))
                        cv2.imwrite(save_path_m, np.uint8(255 * torch_to_np(out_m[i][0]).squeeze()))
                    
                    # 保存输入图像和配准后图像的对比
                    save_path_compare = os.path.join(config['save_path']+config['experiment_name'], 
                                                     '%s_%d_compare.png' % (img_name, step))
                    
                    # 原始y1图像
                    orig_y1_np = np.uint8(255 * torch_to_np(y1).squeeze())
                    orig_y1_np = cv2.merge([orig_y1_np, cr[0].squeeze().numpy(), cb[0].squeeze().numpy()])
                    orig_y1_np = cv2.cvtColor(orig_y1_np, cv2.COLOR_YCrCb2BGR)
                    
                    # 配准后的图像
                    reg_np = np.uint8(255 * torch_to_np(registered_image).squeeze())
                    reg_np = cv2.merge([reg_np, cr[0].squeeze().numpy(), cb[0].squeeze().numpy()])
                    reg_np = cv2.cvtColor(reg_np, cv2.COLOR_YCrCb2BGR)
                    
                    # 固定图像y2
                    y2_np = np.uint8(255 * torch_to_np(y2).squeeze())
                    y2_np = cv2.merge([y2_np, cr[0].squeeze().numpy(), cb[0].squeeze().numpy()])
                    y2_np = cv2.cvtColor(y2_np, cv2.COLOR_YCrCb2BGR)
                    
                    # 合并图像用于比较
                    compare_img = np.hstack((orig_y1_np, reg_np, y2_np))
                    cv2.imwrite(save_path_compare, compare_img)

        t_fusion_end = time.time()
        fusion_mem = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0
        t_total = t_fusion_end - t_img_start
        log.logger.info("Fusion done:       %.1fs | peak mem: %.2fGB" % (t_fusion_end - t_fusion_start, fusion_mem))
        log.logger.info("Total per image:   %.1fs (reg %.1fs + fusion %.1fs)" % (
            t_total, t_reg_end - t_reg_start, t_fusion_end - t_fusion_start))

        # 保存权重到本地（在每次图像处理完成后）
        save_weights(netx, netm, config, img_name)

        for i in range(config['num_source']):
            save_path_s = os.path.join(config['save_path'] + config['experiment_name'], '%s_s%d.png' % (img_name, i))
            cv2.imwrite(save_path_s, np.uint8(255. * torch_to_np(score_map[i]).squeeze()))
            
        # 保存最终的融合结果和配准结果的对比
        with torch.no_grad():
            final_fused = out_x[0]
            final_fused_np = np.uint8(255 * torch_to_np(final_fused).squeeze())
            final_fused_np = cv2.merge([final_fused_np, cr[0].squeeze().numpy(), cb[0].squeeze().numpy()])
            final_fused_np = cv2.cvtColor(final_fused_np, cv2.COLOR_YCrCb2BGR)
            
            reg_np = np.uint8(255 * torch_to_np(registered_image).squeeze())
            reg_np = cv2.merge([reg_np, cr[0].squeeze().numpy(), cb[0].squeeze().numpy()])
            reg_np = cv2.cvtColor(reg_np, cv2.COLOR_YCrCb2BGR)
            
            y2_np = np.uint8(255 * torch_to_np(y2).squeeze())
            y2_np = cv2.merge([y2_np, cr[0].squeeze().numpy(), cb[0].squeeze().numpy()])
            y2_np = cv2.cvtColor(y2_np, cv2.COLOR_YCrCb2BGR)
            
            final_compare = np.hstack((reg_np, y2_np, final_fused_np))
            save_path_final = os.path.join(config['save_path'] + config['experiment_name'], '%s_final_result.png' % (img_name))
            cv2.imwrite(save_path_final, final_compare)
            
if __name__ == '__main__':
    args = parse()

    with open(args.config, mode='r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    # Apply command-line overrides
    if args.override:
        for pair in args.override.split(','):
            key, value = pair.split('=')
            key = key.strip()
            # Auto-convert types
            if value.lower() in ('true', 'false'):
                value = value.lower() == 'true'
            else:
                try:
                    value = int(value)
                except ValueError:
                    try:
                        value = float(value)
                    except ValueError:
                        pass
            config[key] = value
            print(f"Override: {key} = {value}")

    set_random_seed(config['rand_seed'])

    os.makedirs(config['save_path']+config['experiment_name'], exist_ok=True)
    os.makedirs(config['writer_path']+config['experiment_name'], exist_ok=True)
    writer = SummaryWriter(config['writer_path']+config['experiment_name'])
    log = Logger(filename=config['save_path']+config['experiment_name']+'.log', level='debug')

    config_str = ""
    for k, v in config.items():
        config_str += '\n\t{:<30}: {}'.format(k, str(v))
    log.logger.info(config_str)

    main(config, log, writer)

    writer.close()
    log.logger.info("all done at %s" % time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time())))