# AdaHSS

English | [简体中文](README_zh.md)

The AdaHSS predictor outputs a segmentation mask from an RGB image and the spectral bands acquired so far. The AdaHSS policy chooses the next band from the RGB image, the current prediction and the acquired bands. The repository also contains the 8 segmentation baselines and 7 acquisition baselines from the paper's main tables. Both datasets share the same entry points: `--config` selects the dataset and `--method` selects the method.

| Path | Content |
|---|---|
| [predictor/](predictor/) | One file per segmentation method, sharing the [predictor interface](predictor/model.py). The AdaHSS predictor is in [adahss.py](predictor/adahss.py); [sam3_unet.py](predictor/sam3_unet.py) contains SAM3-UNet RGB training and the frozen RGB base. The SAM3-UNet RGB weights are both the paper's RGB baseline and the base of the AdaHSS predictor. |
| [policy/](policy/) | One file per acquisition method. The AdaHSS policy, DIME and SEFA score the unacquired bands; fixed rules return a set for each budget or extend an existing order. [build_bank.py](policy/build_bank.py) uses the frozen predictor and training masks to compute the one-step S-measure gain of each candidate band. |
| [data/](data/) | Scene manifests, RGB–spectrum alignment, intensity scaling, RGB regression residuals, per-band reading and caching. |
| [inference.py](inference.py) | Prediction from a given band set, closed-loop acquisition, baseline inference and output export. |
| [evaluation/](evaluation/) | Segmentation metrics in the original annotation coordinates, per-budget curves and scene averages. |
| [configs/](configs/) | Data paths, the HSOD-BIT-V2 split, weight locations and full-spectrum evaluation precision. |
| [patches/](patches/) | Changes applied to the upstream baseline sources. |

## Environment

Run the following commands from the repository root. AdaHSS, SAM3-UNet, PoolNet, ZoomNeXt, BiRefNet, DSSN and HyperSIGMA use Python 3.11, PyTorch 2.8.0, torchvision 0.23.0 and CUDA 12.8.

```bash
bash fetch_upstream.sh
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

`fetch_upstream.sh` downloads each baseline's upstream source at the commit listed below into `third_party/` and applies the two changes in `patches/`: HSI-Adapter accepts rectangular inputs whose sides are multiples of 16, and the SAM3 package no longer imports its video and training modules on initialization.

HSI-Adapter and DSTC use a separate Python 3.11 environment with PyTorch 2.0.1, torchvision 0.15.2 and CUDA 11.8. Use a CUDA toolkit and C++ compiler that match PyTorch, and install the matching MMCV. HSI-Adapter needs its bundled deformable attention operator compiled; DSTC compiles its clustering operator on first import.

```bash
python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-cu118.txt
python -m pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
python -m pip install --no-build-isolation ./third_party/hsi_adapter/external/ms_deformable_attention
```

| Method | Upstream repository | Commit | Initialization weights source |
|---|---|---|---|
| SAM3-UNet | [WZH0120/SAM3-UNet](https://github.com/WZH0120/SAM3-UNet) | `aca5dd7` | [sam3.pt](https://huggingface.co/facebook/sam3) |
| PoolNet | [backseason/PoolNet](https://github.com/backseason/PoolNet) | `16b77d9` | [resnet50_caffe.pth](https://drive.google.com/open?id=1Q2Fg2KZV8AzNdWNjNgcavffKJBChdBgy) |
| ZoomNeXt | [lartpang/ZoomNeXt](https://github.com/lartpang/ZoomNeXt) | `614af43` | [pvt_v2_b2.pth](https://github.com/whai362/PVT/releases/download/v2/pvt_v2_b2.pth) |
| BiRefNet | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | `97e4f35` | [swin_large_patch4_window12_384_22kto1k.pth](https://drive.google.com/drive/folders/1cmce_emsS8A5ha5XT2c_CZiJzlLM81ms) |
| DSSN | [laprf/HRSSD](https://github.com/laprf/HRSSD) | `91671bc` | [mobilenet_v2-b0353104.pth](https://download.pytorch.org/models/mobilenet_v2-b0353104.pth) |
| HSI-Adapter | [robot-learning-freiburg/HSI-Adapter](https://github.com/robot-learning-freiburg/HSI-Adapter) | `e615be9` | [dinov2_vitb14_pretrain.pth](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth) |
| HyperSIGMA | [WHU-Sigma/HyperSIGMA](https://github.com/WHU-Sigma/HyperSIGMA) | `07e9ea2` | [spat-vit-base-ultra-checkpoint-1599.pth and spec-vit-base-ultra-checkpoint-1599.pth](https://huggingface.co/WHU-Sigma/HyperSIGMA) |
| DSTC | [laprf/DSTC](https://github.com/laprf/DSTC) | `765951e` | [resnet18-f37072fd.pth](https://download.pytorch.org/models/resnet18-f37072fd.pth) |

## Weights

The AdaHSS weights and the baseline initialization weights are on [Hugging Face](https://huggingface.co/MezoBlast/AdaHSS). Download SAM3 from its official repository: accept the SAM License on the [facebook/sam3](https://huggingface.co/facebook/sam3) page and sign in with `hf auth login` first.

```bash
hf download MezoBlast/AdaHSS --local-dir weights
hf download facebook/sam3 sam3.pt --local-dir weights
```

Add `--exclude "pretrained/*"` for inference only, or `--include "hypercod/*"` for a single dataset.

| File | Content | Size |
|---|---|---:|
| `hypercod/sam3_unet_rgb.pt` | SAM3-UNet RGB base trained on HyperCOD | 1.8 GB |
| `hypercod/adahss_predictor.pt` | AdaHSS predictor spectral branch | 3.3 MB |
| `hypercod/adahss_policy.pt` | AdaHSS policy | 99 MB |
| `hsod-bit-v2/` | The same three files for HSOD-BIT-V2 | 1.9 GB |
| `pretrained/` | Initialization weights of the 7 baselines above, identical to the original sources | 4.2 GB |
| `sam3.pt` | Official SAM3 weights, downloaded separately | 3.4 GB |

The RGB bases contain the frozen SAM3 trunk, bit-identical to the official `sam3.pt`. These weights are released under the SAM License in `weights/LICENSE_SAM.txt`; files in `pretrained/` keep the licenses of their sources.

## Data

The configs expect the datasets under `datasets/` and the weights under `weights/` in the repository root. Relative paths in a config resolve against the config's own directory; change `data_root` if a dataset lives elsewhere.

```text
datasets/HyperCOD/{train,test}/{RGB,GT,hyperspectral}
datasets/HSODBIT-V2/{color,ground_truth,hyperspectral}
```

## Training

The examples below use HyperCOD. Replace `cfg` with `configs/hsod_bit_v2.json` to train on HSOD-BIT-V2 with the same entry points. HyperCOD uses the official 280/70 split; HSOD-BIT-V2 uses the 400/100 split shipped with this repository.

```bash
cfg=configs/hypercod.json
python -m data.prepare --config "$cfg"
python -m predictor.train --config "$cfg" --method sam3_unet
python -m data.prepare --config "$cfg" --stage cache
python -m predictor.train --config "$cfg" --method adahss
python -m policy.build_bank --config "$cfg"
python -m policy.train --config "$cfg" --method adahss
```

The RGB base trains for 150 epochs. The spectral branch trains for 150 epochs on the frozen RGB base, drawing random band subsets and computing the main segmentation loss plus a spectral auxiliary loss with weight 0.4. The cache stage stores the scaled spectra, RGB linear-regression residuals and frozen RGB features for repeated training. The manifest stage converts raw MAT/H5 cubes to per-band NPY; existing NPY files are used directly. HyperCOD training scene 22 has 400 raw bands: AdaHSS linearly interpolates it to the paper's 200 wavelength coordinates, and the full-spectrum baselines keep the input that averages each pair of adjacent bands. The 15 rotated HSOD-BIT-V2 annotations are aligned before training, and predictions are rotated back to the original annotation coordinates for evaluation.

Label generation samples 4 random trajectories on each training scene and keeps 90 prefix states. Starting from the same acquired set, each state labels up to 49 candidate bands with their one-step S-measure gain. The policy draws 64 random states per step and trains with a Huber loss for 64,000 steps. Training writes the RGB base, predictor and policy to `work_dir/sam3_unet/model.pt`, `work_dir/adahss/model.pt` and `work_dir/policy/adahss/model.pt`. The config fields `rgb_checkpoint`, `predictor_checkpoint` and `policy_checkpoint` point to the released weights by default; to use your own, set them to these paths after the corresponding stage.

| Purpose | Methods | Entry point |
|---|---|---|
| Segmentation | `sam3_unet`, `poolnet`, `zoomnext`, `birefnet`, `dssn`, `hsi_adapter`, `hypersigma`, `dstc`, `adahss` | `python -m predictor.train --config "$cfg" --method METHOD` |
| Learned or fitted acquisition | `adahss`, `dime`, `sefa`, `fixed_anchor`, `population_greedy` | `python -m policy.train --config "$cfg" --method METHOD` |
| Rule-based acquisition | `uniform`, `farthest_point`, `rgb_anchor` | Select with `--policy` at inference. RGB anchor reuses the AdaHSS policy's first RGB choice. |

## Inference and evaluation

```bash
python -m inference --config "$cfg" --bands 20 60 100 --output runs/three_bands
python -m inference --config "$cfg" --policy adahss --budget 8 --output runs/adaptive
python -m evaluation.evaluate --config "$cfg" --method adahss --metric-device cuda --output runs/full_spectrum
python -m evaluation.evaluate --config "$cfg" --policy adahss --budget 16 --metric-device cuda --output runs/curve
```

Band indices start at 0. Passing `--bands` with no indices gives the RGB-only prediction; omitting both `--bands` and `--policy` uses all 200 bands. Acquisition inference writes a probability map and the selected bands for each budget. Segmentation baselines are selected with `--method`, and `--checkpoint` loads trained weights. Acquisition baselines take trained weights or a fitted rule JSON through `--policy-weights`. All probability maps are saved at the original annotation resolution.

Evaluation computes S-measure, mean E-measure, IoU, MAE and adaptive F in the original annotation coordinates. IoU thresholds probabilities at 0.5. Every scene has equal weight; S, E, IoU and F are reported in percent and MAE in 0–1. Acquisition evaluation records each budget; for budgets of at least 16 it computes the normalized trapezoidal area under each scene's 0–16 curve and averages over scenes. The report is written to `metrics.json` and per-scene records to `scenes.jsonl`.
