# CRFN: Cascaded Image Registration and Fusion Network

**Depth-of-field enhancement in optical coherence tomography via a cascaded image registration and fusion network for multi-focus imaging**

## Overview

CRFN is a training-free, self-optimization framework for multi-focus OCT image registration and fusion. It operates in two cascaded stages:

1. **Registration Module**: A displacement field predictor network (DFPN) with a spatial transformer network (STN) aligns multi-focus images acquired at different focal planes.
2. **Fusion Module**: A focus map estimation network (FMEN) and an image fusion network (IFN) selectively combine complementary focus information, guided by prior focus maps and a binary difference map.

The entire framework optimizes directly on each input image pair without requiring pre-trained models or external training datasets.

## Method

<p align="center">
  <img src="docs/framework.png" width="800"/>
</p>

### Key Components

- **DFPN + STN** (Stage 1): Estimates dense displacement fields for non-rigid registration of multi-focus B-scan images
- **FMEN**: Generates focus probability maps guided by local energy-based prior focus maps (Eq. 11-12)
- **IFN**: Takes registered images and binary difference map as input to produce the final fused image
- **Difference Map**: Binary mask distinguishing sample regions from background, concatenated to IFN input

### Loss Functions

- **Registration**: NCC similarity loss + smoothness regularization
- **Fusion**: L1/SSIM reconstruction loss + prior guidance loss (L_guide)

## Installation

```bash
git clone https://github.com/MaybeRichard/CRFN.git
cd CRFN
pip install -r requirements.txt
```

## Usage

### 2D Fusion

```bash
# Run with default config
python main.py --config ./config/default.yaml

# Custom data path
python main.py --config ./config/default.yaml --override "data_path=./your_data,experiment_name=your_exp"
```

### 3D Volume Fusion (Slice-by-slice)

```bash
# Place 3D .mat volumes in data/3D/, then run:
python run_3d_fusion.py
```

### Configuration

Key parameters in `config/default.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lr` | 0.01 | Fusion network learning rate |
| `alpha` | 20 | L_guide (prior guidance) weight |
| `alpha_reg` | 1.0 | Registration smoothness weight |
| `reg_num_iter` | 15000 | Registration optimization iterations |
| `num_iter` | 1300 | Fusion optimization iterations |
| `diff_threshold` | 10 | Binary difference map threshold (0-255 scale) |
| `thresh` | 600 | Iteration to switch loss from L1 to SSIM |

### Data Format

Place image pairs in `data/demo/` following the MFI-WHU structure:
```
data/demo/
├── source_1/    # First focal plane images
│   └── *.tif or *.jpg
└── source_2/    # Second focal plane images
    └── *.png or *.jpg
```

### Output

Results are saved to `result/{experiment_name}/`:
- `*_x.png`: Fused images at each save step
- `*_m0.png`, `*_m1.png`: Focus probability maps
- `*_s0.png`, `*_s1.png`: Prior focus score maps
- `*_registered.png`: Registered images
- `*_flow.png`: Displacement field visualization

## Citation

If you find this code useful, please cite our paper:

```bibtex
@article{chu2026crfn,
  title={Depth-of-field enhancement in optical coherence tomography via a cascaded image registration and fusion network for multi-focus imaging},
  author={Chu, Yuhui and Li, Sicheng and Tan, Huabing and Dan, Mai and Zhao, Yunpeng and Zhao, Pengpeng},
  journal={Journal of Biomedical Optics},
  year={2026}
}
```

## Acknowledgments

This work builds upon:
- [ZMFF](https://github.com/junjun-jiang/ZMFF) - Zero-shot Multi-Focus image Fusion
- [VoxelMorph](https://github.com/voxelmorph/voxelmorph) - Learning-based image registration
- [Deep Image Prior](https://dmitryulyanov.github.io/deep_image_prior) - Training-free image reconstruction

## License

This project is licensed under the MIT License.
