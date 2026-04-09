"""
3D volume fusion: slice-by-slice ZMFF+Reg+Diff on 3D OCT volumes.
Saves fused volume as .npy and .mat, plus per-slice metrics and representative visualizations.
"""
import os, sys, cv2, time
import numpy as np, torch
import torch.nn.functional as F
import scipy.io as sio
from tqdm import tqdm
from torchvision import transforms
from skimage.metrics import structural_similarity as ssim_fn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_3D = os.path.join(BASE_DIR, 'data', '3D')
OUT_3D = os.path.join(DATA_3D, 'results')
os.makedirs(OUT_3D, exist_ok=True)

from model import VoxelNet
from network.losses import gradient_loss, ncc_loss
from util.common_utils import torch_to_np, set_random_seed, local_energy_intensity, get_noise
from network.skip import skip
from network.loss import Loss

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tf = transforms.ToTensor()

DEFAULT = {'lr': 0.01, 'alpha': 20, 'beta': 0.05, 'thresh': 600, 'num_iter': 1300,
           'scales': 1, 'num_source': 2, 'rate': 1, 'pad': 'reflection',
           'reg_noise_std': 0.001, 'percep_freq': 100, 'input_channelm': 2}

PAIRS_3D = [
    ('Pig_Eyes_2', 'Pig_Eyes_2_3D_432x432x150_dpt_4p75.mat', 'Pig_Eyes_2_3D_432x432x150_dpt_5p75.mat'),
    ('Pig_Eyes_3', 'Pig_Eyes_3_3D_432x432x150_dpt_4p75.mat', 'Pig_Eyes_3_3D_432x432x150_dpt_5p75.mat'),
    ('Pig_Eyes_3_V2', 'Pig_Eyes_3_3D_432x432x150_dpt_4p75-V2.mat', 'Pig_Eyes_3_3D_432x432x150_dpt_5p75-V2.mat'),
]


def load_volume(mat_path):
    """Load 3D volume from mat file, normalize to 0-1."""
    data = sio.loadmat(mat_path)['Data_OCT_cropped_resized']  # (H, W, N_slices)
    dmin, dmax = data.min(), data.max()
    return ((data - dmin) / (dmax - dmin)).astype(np.float32)


def slice_to_tensor(vol_slice):
    """Convert a single 2D slice (H,W) float32 [0,1] to tensor [1,1,H,W]."""
    return torch.from_numpy(vol_slice).unsqueeze(0).unsqueeze(0).to(device)


def run_registration_slice(y1_t, y2_t, alpha_reg=1.0):
    n, c, h, w = y1_t.shape
    U = [[3,2,1]]*4 + [[3,1,1]]*5
    netr = VoxelNet(2, [16,32,32,32], [32,32,32,32,8,8], [h,w], U).to(device)
    opt = torch.optim.Adam(netr.getUnet().parameters(), lr=0.00004)
    for _ in range(15000):
        opt.zero_grad()
        flow = netr.calUnet(y1_t, y2_t)
        m2f = netr.calSTN(y1_t, flow)
        loss = ncc_loss(m2f, y2_t) + alpha_reg * gradient_loss(flow)
        loss.backward()
        opt.step()
    with torch.no_grad():
        registered = netr.calSTN(y1_t, flow)
        flow_np = flow.detach().cpu().numpy().squeeze()
    del netr; torch.cuda.empty_cache()
    return registered, flow_np


def compute_score_maps(y_list, energy_window=7, score_tau=0.04):
    E1 = local_energy_intensity(y_list[0], window_size=energy_window)
    E2 = local_energy_intensity(y_list[1], window_size=energy_window)
    d = (torch.abs(y_list[0] - y_list[1]) > score_tau).float()
    S1 = torch.where(d > 0, torch.where(E1 >= E2, torch.ones_like(E1), torch.zeros_like(E1)),
                     0.5 * torch.ones_like(E1))
    S2 = torch.where(d > 0, torch.where(E1 < E2, torch.ones_like(E1), torch.zeros_like(E1)),
                     0.5 * torch.ones_like(E1))
    return [S1, S2]


def run_fusion_slice(y_list, input_channelx=3, extra_input=None, alpha=20):
    set_random_seed(17)
    n, c, h, w = y_list[0].shape
    img_size = [h, w]
    config = {**DEFAULT, 'img_size': img_size, 'alpha': alpha}

    net_inputx = torch.cat(y_list + [extra_input], dim=1).to(device) if extra_input is not None else torch.cat(y_list, dim=1).to(device)
    in_ch = input_channelx if extra_input is not None else 2
    netx = skip(in_ch, 1, channels=[128]*5, channels_skip=16, upsample_mode='bilinear',
                attention_mode='None', need_bias=False, pad=config['pad'],
                act_fun='LeakyReLU', scales=1).to(device)

    net_inputm, netm = [], []
    for i in range(2):
        noise = get_noise(spatial_size=img_size, input_channel=2, input_type='noise').to(device)
        net_inputm.append(noise)
        netm.append(skip(2, 1, channels=[128]*3, channels_skip=16, upsample_mode='bilinear',
                         attention_mode='None', need_bias=False, pad=config['pad'],
                         act_fun='LeakyReLU', scales=1).to(device))

    params = [{'params': netx.parameters()}, {'params': net_inputx}]
    for i in range(2):
        params.extend([{'params': netm[i].parameters()}, {'params': net_inputm[i]}])
    optimizer = torch.optim.Adam(params, lr=config['lr'])
    from torch.optim.lr_scheduler import MultiStepLR
    scheduler = MultiStepLR(optimizer, milestones=[200, 400, 800], gamma=0.5)

    sx = net_inputx.detach().clone(); nx = net_inputx.detach().clone()
    sm = [m.detach().clone() for m in net_inputm]; nm = [m.detach().clone() for m in net_inputm]
    score_map = compute_score_maps(y_list)
    loss_fn = Loss(config, device)

    for step in range(config['num_iter']):
        optimizer.zero_grad()
        if config['reg_noise_std'] > 0:
            net_inputx = sx + (nx.normal_() * config['reg_noise_std'])
            for i in range(2):
                net_inputm[i] = sm[i] + (nm[i].normal_() * config['reg_noise_std'])
        out_x = netx(net_inputx)
        out_x = [F.interpolate(o, size=img_size, mode='bilinear', align_corners=False) for o in out_x]
        out_m = []
        for i in range(2):
            out_m.append(netm[i](net_inputm[i]))
            out_m[i] = [F.interpolate(o, size=img_size, mode='bilinear', align_corners=False) for o in out_m[i]]
        losses = loss_fn(out_x, out_m, y_list, score_map, step)
        losses['total_loss'].backward()
        optimizer.step()
        scheduler.step()

    with torch.no_grad():
        fused = out_x[0].squeeze().cpu().numpy()  # (H, W), float [0,1]
        m0 = out_m[0][0].squeeze().cpu().numpy()
        m1 = out_m[1][0].squeeze().cpu().numpy()
    del netx, netm, optimizer; torch.cuda.empty_cache()
    return fused, m0, m1


# ── Metrics ──
def _g(im): return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if len(im.shape) > 2 else im
def ncc_2d(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    a = (a - a.mean()) / (a.std() + 1e-10)
    b = (b - b.mean()) / (b.std() + 1e-10)
    return np.mean(a * b)
def ssim_2d(a, b): return ssim_fn(a, b, data_range=1.0)
def gmag_2d(im):
    im_u8 = np.uint8(im * 255)
    gx = cv2.Sobel(im_u8, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(im_u8, cv2.CV_64F, 0, 1, ksize=3)
    return np.mean(np.sqrt(gx**2 + gy**2))


if __name__ == '__main__':
    t0_total = time.time()

    for vol_name, f1_name, f2_name in PAIRS_3D:
        vol_dir = os.path.join(OUT_3D, vol_name)
        os.makedirs(vol_dir, exist_ok=True)

        # Check if already completed
        if os.path.exists(os.path.join(vol_dir, 'fused_volume.npy')):
            print(f'[skip] {vol_name}: already completed')
            continue

        print(f'\n{"="*60}')
        print(f'  {vol_name}: {f1_name} + {f2_name}')
        print(f'{"="*60}')

        # Load volumes
        vol1 = load_volume(os.path.join(DATA_3D, f1_name))  # (H, W, N)
        vol2 = load_volume(os.path.join(DATA_3D, f2_name))
        H, W, N = vol1.shape
        print(f'  Volume shape: {H}x{W}x{N}')

        # Output arrays
        fused_vol = np.zeros((H, W, N), dtype=np.float32)
        reg_vol = np.zeros((H, W, N), dtype=np.float32)
        flow_vol = np.zeros((2, H, W, N), dtype=np.float32)
        m0_vol = np.zeros((H, W, N), dtype=np.float32)
        m1_vol = np.zeros((H, W, N), dtype=np.float32)

        # Per-slice metrics
        metrics = {'ncc_before': [], 'ncc_after': [], 'ssim_before': [], 'ssim_after': [],
                   'gmag_src1': [], 'gmag_src2': [], 'gmag_fused': []}

        # Slice-by-slice processing
        t0_vol = time.time()
        for i in tqdm(range(N), desc=f'  {vol_name}'):
            s1 = vol1[:, :, i]  # (H, W) float [0,1]
            s2 = vol2[:, :, i]

            y1_t = slice_to_tensor(s1)
            y2_t = slice_to_tensor(s2)

            # Registration
            reg_t, flow_np = run_registration_slice(y1_t, y2_t)
            reg_slice = reg_t.squeeze().cpu().numpy()

            # Diff map
            diff = np.abs(reg_slice - s2)
            B_tilde = torch.from_numpy((diff > 0.04).astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)

            # Fusion
            fused_slice, m0, m1 = run_fusion_slice([reg_t, y2_t], input_channelx=3, extra_input=B_tilde)

            # Store
            fused_vol[:, :, i] = fused_slice
            reg_vol[:, :, i] = reg_slice
            flow_vol[:, :, :, i] = flow_np
            m0_vol[:, :, i] = m0
            m1_vol[:, :, i] = m1

            # Metrics
            metrics['ncc_before'].append(ncc_2d(s1, s2))
            metrics['ncc_after'].append(ncc_2d(reg_slice, s2))
            metrics['ssim_before'].append(ssim_2d(s1, s2))
            metrics['ssim_after'].append(ssim_2d(reg_slice, s2))
            metrics['gmag_src1'].append(gmag_2d(s1))
            metrics['gmag_src2'].append(gmag_2d(s2))
            metrics['gmag_fused'].append(gmag_2d(fused_slice))

            del y1_t, y2_t, reg_t; torch.cuda.empty_cache()

            # Progress log every 10 slices
            if (i + 1) % 10 == 0:
                elapsed = time.time() - t0_vol
                eta = elapsed / (i + 1) * (N - i - 1)
                print(f'    Slice {i+1}/{N}: elapsed {elapsed/60:.1f}min, ETA {eta/60:.1f}min')

        vol_time = time.time() - t0_vol
        print(f'  Volume done in {vol_time/60:.1f}min ({vol_time/N:.1f}s/slice)')

        # ── Save results ──
        # 1. Fused volume as npy and mat
        np.save(os.path.join(vol_dir, 'fused_volume.npy'), fused_vol)
        sio.savemat(os.path.join(vol_dir, 'fused_volume.mat'),
                    {'fused_volume': fused_vol}, do_compression=True)

        # 2. Registered volume
        np.save(os.path.join(vol_dir, 'registered_volume.npy'), reg_vol)
        sio.savemat(os.path.join(vol_dir, 'registered_volume.mat'),
                    {'registered_volume': reg_vol}, do_compression=True)

        # 3. Flow field volume
        np.save(os.path.join(vol_dir, 'flow_volume.npy'), flow_vol)

        # 4. Focus maps
        np.save(os.path.join(vol_dir, 'focus_map_0.npy'), m0_vol)
        np.save(os.path.join(vol_dir, 'focus_map_1.npy'), m1_vol)

        # 5. Per-slice metrics as csv
        import csv
        with open(os.path.join(vol_dir, 'slice_metrics.csv'), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['slice', 'ncc_before', 'ncc_after', 'ssim_before', 'ssim_after',
                             'gmag_src1', 'gmag_src2', 'gmag_fused'])
            for i in range(N):
                writer.writerow([i, metrics['ncc_before'][i], metrics['ncc_after'][i],
                                 metrics['ssim_before'][i], metrics['ssim_after'][i],
                                 metrics['gmag_src1'][i], metrics['gmag_src2'][i],
                                 metrics['gmag_fused'][i]])

        # 6. Representative B-scan slices as images
        vis_dir = os.path.join(vol_dir, 'visualizations')
        os.makedirs(vis_dir, exist_ok=True)
        for idx in [0, N//4, N//2, 3*N//4, N-1]:
            prefix = f'slice_{idx:03d}'
            cv2.imwrite(os.path.join(vis_dir, f'{prefix}_src1.png'),
                        np.uint8(vol1[:, :, idx] * 255))
            cv2.imwrite(os.path.join(vis_dir, f'{prefix}_src2.png'),
                        np.uint8(vol2[:, :, idx] * 255))
            cv2.imwrite(os.path.join(vis_dir, f'{prefix}_registered.png'),
                        np.uint8(reg_vol[:, :, idx] * 255))
            cv2.imwrite(os.path.join(vis_dir, f'{prefix}_fused.png'),
                        np.uint8(np.clip(fused_vol[:, :, idx], 0, 1) * 255))
            # Flow magnitude
            fl = flow_vol[:, :, :, idx]
            mag = np.sqrt(fl[0]**2 + fl[1]**2)
            mag_norm = np.uint8(np.clip(mag / (mag.max() + 1e-10) * 255, 0, 255))
            cv2.imwrite(os.path.join(vis_dir, f'{prefix}_flow_mag.png'),
                        cv2.applyColorMap(mag_norm, cv2.COLORMAP_JET))

        # 7. En face views at different depths
        enface_dir = os.path.join(vol_dir, 'enface')
        os.makedirs(enface_dir, exist_ok=True)
        for depth in [50, 100, 150, 200, 250, 300, 350]:
            if depth >= H: continue
            cv2.imwrite(os.path.join(enface_dir, f'depth_{depth}_src1.png'),
                        np.uint8(vol1[depth, :, :] * 255))
            cv2.imwrite(os.path.join(enface_dir, f'depth_{depth}_src2.png'),
                        np.uint8(vol2[depth, :, :] * 255))
            cv2.imwrite(os.path.join(enface_dir, f'depth_{depth}_fused.png'),
                        np.uint8(np.clip(fused_vol[depth, :, :], 0, 1) * 255))

        # 8. Summary
        avg_metrics = {k: np.mean(v) for k, v in metrics.items()}
        with open(os.path.join(vol_dir, 'summary.txt'), 'w') as f:
            f.write(f'Volume: {vol_name}\n')
            f.write(f'Shape: {H}x{W}x{N}\n')
            f.write(f'Processing time: {vol_time/60:.1f} min ({vol_time/N:.1f} s/slice)\n\n')
            f.write(f'Average metrics:\n')
            for k, v in avg_metrics.items():
                f.write(f'  {k}: {v:.4f}\n')

        print(f'  Average NCC: before={avg_metrics["ncc_before"]:.4f}, after={avg_metrics["ncc_after"]:.4f}')
        print(f'  Average G_mag: src1={avg_metrics["gmag_src1"]:.2f}, src2={avg_metrics["gmag_src2"]:.2f}, fused={avg_metrics["gmag_fused"]:.2f}')
        print(f'  Saved to: {vol_dir}/')

    total_time = time.time() - t0_total
    print(f'\n\nAll 3D volumes done in {total_time/3600:.1f} hours')
