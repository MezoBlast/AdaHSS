# AdaHSS

[English](README.md) | 简体中文

AdaHSS predictor 根据 RGB 和已采集的光谱波段输出分割掩码。AdaHSS policy 根据 RGB、当前预测及已采波段选择下一波段。仓库包含论文主表的 8 个分割基线和 7 个采集基线。两个数据集共用同一组入口，切换数据集使用 `--config`，选择方法使用 `--method`。

| 位置 | 内容 |
|---|---|
| [predictor/](predictor/) | 每个分割方法一个文件，共用 [predictor 接口](predictor/model.py)。AdaHSS predictor 见 [adahss.py](predictor/adahss.py)；[sam3_unet.py](predictor/sam3_unet.py) 包含 SAM3-UNet 的 RGB 训练和冻结的 RGB 基座。SAM3-UNet 的 RGB 权重同时是论文的 RGB 基线和 AdaHSS predictor 的基座。 |
| [policy/](policy/) | 每个采集方法一个文件。AdaHSS policy、DIME 和 SEFA 对未采波段打分，固定规则按预算返回集合或扩展已有序列。[build_bank.py](policy/build_bank.py) 用冻结的 predictor 和训练掩码计算候选波段的一步 S-measure 增益。 |
| [data/](data/) | 场景清单、RGB 与光谱坐标对齐、强度缩放、RGB 回归残差、按波段读取和缓存。 |
| [inference.py](inference.py) | 给定波段集合预测、闭环采集、基线推理及结果导出。 |
| [evaluation/](evaluation/) | 原始标注坐标上的分割指标、逐预算曲线及场景平均。 |
| [configs/](configs/) | 数据路径、HSOD-BIT-V2 划分、权重位置和全光谱评测精度。 |
| [patches/](patches/) | 应用到上游基线源码的修改。 |

## 环境

在仓库根目录运行以下命令。AdaHSS、SAM3-UNet、PoolNet、ZoomNeXt、BiRefNet、DSSN 和 HyperSIGMA 使用 Python 3.11、PyTorch 2.8.0、torchvision 0.23.0 和 CUDA 12.8。

```bash
bash fetch_upstream.sh
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

`fetch_upstream.sh` 把各基线的上游源码按下表的提交下载到 `third_party/`，并应用 `patches/` 中的两处修改：HSI-Adapter 支持边长为 16 倍数的矩形输入，SAM3 包的初始化不再导入视频和训练模块。

HSI-Adapter 和 DSTC 使用单独的 Python 3.11 环境、PyTorch 2.0.1、torchvision 0.15.2 和 CUDA 11.8。使用与 PyTorch 匹配的 CUDA toolkit 和 C++ 编译器，安装相应版本的 MMCV。HSI-Adapter 需要编译随源码提供的变形注意力算子，DSTC 在首次导入时编译其聚类算子。

```bash
python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-cu118.txt
python -m pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
python -m pip install --no-build-isolation ./third_party/hsi_adapter/external/ms_deformable_attention
```

| 方法 | 上游仓库 | 提交 | 初始化权重来源 |
|---|---|---|---|
| SAM3-UNet | [WZH0120/SAM3-UNet](https://github.com/WZH0120/SAM3-UNet) | `aca5dd7` | [sam3.pt](https://huggingface.co/facebook/sam3) |
| PoolNet | [backseason/PoolNet](https://github.com/backseason/PoolNet) | `16b77d9` | [resnet50_caffe.pth](https://drive.google.com/open?id=1Q2Fg2KZV8AzNdWNjNgcavffKJBChdBgy) |
| ZoomNeXt | [lartpang/ZoomNeXt](https://github.com/lartpang/ZoomNeXt) | `614af43` | [pvt_v2_b2.pth](https://github.com/whai362/PVT/releases/download/v2/pvt_v2_b2.pth) |
| BiRefNet | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | `97e4f35` | [swin_large_patch4_window12_384_22kto1k.pth](https://drive.google.com/drive/folders/1cmce_emsS8A5ha5XT2c_CZiJzlLM81ms) |
| DSSN | [laprf/HRSSD](https://github.com/laprf/HRSSD) | `91671bc` | [mobilenet_v2-b0353104.pth](https://download.pytorch.org/models/mobilenet_v2-b0353104.pth) |
| HSI-Adapter | [robot-learning-freiburg/HSI-Adapter](https://github.com/robot-learning-freiburg/HSI-Adapter) | `e615be9` | [dinov2_vitb14_pretrain.pth](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth) |
| HyperSIGMA | [WHU-Sigma/HyperSIGMA](https://github.com/WHU-Sigma/HyperSIGMA) | `07e9ea2` | [spat-vit-base-ultra-checkpoint-1599.pth 和 spec-vit-base-ultra-checkpoint-1599.pth](https://huggingface.co/WHU-Sigma/HyperSIGMA) |
| DSTC | [laprf/DSTC](https://github.com/laprf/DSTC) | `765951e` | [resnet18-f37072fd.pth](https://download.pytorch.org/models/resnet18-f37072fd.pth) |

## 权重

AdaHSS 的权重和各基线的初始化权重发布在 [Hugging Face](https://huggingface.co/MezoBlast/AdaHSS)。SAM3 权重从官方仓库下载，需先在 [facebook/sam3](https://huggingface.co/facebook/sam3) 页面同意 SAM License 并登录 `hf auth login`。

```bash
hf download MezoBlast/AdaHSS --local-dir weights
hf download facebook/sam3 sam3.pt --local-dir weights
```

只做推理时可加 `--exclude "pretrained/*"`，只用一个数据集时可加 `--include "hypercod/*"`。

| 文件 | 内容 | 大小 |
|---|---|---:|
| `hypercod/sam3_unet_rgb.pt` | HyperCOD 上训练的 SAM3-UNet RGB 基座 | 1.8 GB |
| `hypercod/adahss_predictor.pt` | AdaHSS predictor 光谱分支 | 3.3 MB |
| `hypercod/adahss_policy.pt` | AdaHSS policy | 99 MB |
| `hsod-bit-v2/` | HSOD-BIT-V2 上的同名三个文件 | 1.9 GB |
| `pretrained/` | 上表 7 个基线的初始化权重，与原始来源相同 | 4.2 GB |
| `sam3.pt` | 官方 SAM3 权重，单独下载 | 3.4 GB |

RGB 基座包含冻结的 SAM3 主干，与官方 `sam3.pt` 逐位相同。这些权重遵循 SAM License，见 `weights/LICENSE_SAM.txt`；`pretrained/` 中的文件沿用各自来源的许可。

## 数据

配置文件默认数据位于仓库根目录下的 `datasets/`，权重位于 `weights/`。配置文件中的相对路径以该文件所在目录为准，数据集在其他位置时修改 `data_root`。

```text
datasets/HyperCOD/{train,test}/{RGB,GT,hyperspectral}
datasets/HSODBIT-V2/{color,ground_truth,hyperspectral}
```

## 训练

以下示例使用 HyperCOD。将 `cfg` 换成 `configs/hsod_bit_v2.json` 即可使用相同入口训练 HSOD-BIT-V2。HyperCOD 使用官方 280/70 划分，HSOD-BIT-V2 使用随仓库提供的 400/100 划分。

```bash
cfg=configs/hypercod.json
python -m data.prepare --config "$cfg"
python -m predictor.train --config "$cfg" --method sam3_unet
python -m data.prepare --config "$cfg" --stage cache
python -m predictor.train --config "$cfg" --method adahss
python -m policy.build_bank --config "$cfg"
python -m policy.train --config "$cfg" --method adahss
```

RGB 基座训练 150 轮。光谱分支在冻结的 RGB 基座上训练 150 轮，抽取随机波段子集并计算主分割损失及权重 0.4 的光谱辅助损失。缓存阶段保存缩放后的光谱、RGB 线性回归残差和冻结的 RGB 特征，供反复训练使用。原始 MAT/H5 在清单准备阶段转换为按波段读取的 NPY。已有 NPY 可直接使用。HyperCOD 训练场景 22 有 400 个原始波段。AdaHSS 把它线性插值到论文的 200 个波长坐标，全光谱基线沿用相邻两波段取均值的输入。HSOD-BIT-V2 的 15 个旋转标注在训练前对齐，评测时将预测转回原始标注坐标。

标签生成阶段在每个训练场景上采样 4 条随机轨迹，保存 90 个前缀状态。每个状态从同一已采集合出发，为最多 49 个候选波段标注一步 S-measure 增益。Policy 每次随机取 64 个状态，以 Huber 损失更新，训练 64,000 步。训练结束后，RGB 基座、predictor 和 policy 分别写入 `work_dir/sam3_unet/model.pt`、`work_dir/adahss/model.pt` 和 `work_dir/policy/adahss/model.pt`。配置中的 `rgb_checkpoint`、`predictor_checkpoint` 和 `policy_checkpoint` 默认指向发布的权重；使用自己训练的权重时，在完成对应阶段后把它们改为上述路径。

| 用途 | 方法名 | 入口 |
|---|---|---|
| 分割 | `sam3_unet`、`poolnet`、`zoomnext`、`birefnet`、`dssn`、`hsi_adapter`、`hypersigma`、`dstc`、`adahss` | `python -m predictor.train --config "$cfg" --method 方法名` |
| 学习或拟合选带 | `adahss`、`dime`、`sefa`、`fixed_anchor`、`population_greedy` | `python -m policy.train --config "$cfg" --method 方法名` |
| 直接选带 | `uniform`、`farthest_point`、`rgb_anchor` | 推理时用 `--policy` 选择。RGB anchor 复用 AdaHSS policy 的 RGB 首选。 |

## 推理和评测

```bash
python -m inference --config "$cfg" --bands 20 60 100 --output runs/three_bands
python -m inference --config "$cfg" --policy adahss --budget 8 --output runs/adaptive
python -m evaluation.evaluate --config "$cfg" --method adahss --metric-device cuda --output runs/full_spectrum
python -m evaluation.evaluate --config "$cfg" --policy adahss --budget 16 --metric-device cuda --output runs/curve
```

指定波段使用从 0 开始的索引。单独传入 `--bands` 对应 RGB-only。省略 `--bands` 和 `--policy` 对应全部 200 波段。采集推理按预算输出概率图和选带记录。分割基线用 `--method` 选择，可用 `--checkpoint` 指定训练所得权重。采集基线可用 `--policy-weights` 指定训练权重或拟合出的规则 JSON。所有方法的概率图都以原始标注分辨率保存。

评测在原始标注坐标计算 S-measure、mean E-measure、IoU、MAE 和 adaptive F。IoU 的概率阈值为 0.5。每个场景等权，S、E、IoU 和 F 以百分制报告，MAE 使用 0–1。采集评测逐预算记录结果，在预算至少为 16 时，对每个场景的 0–16 曲线计算归一化梯形面积，再做场景平均。报告写入 `metrics.json`，逐场景记录写入 `scenes.jsonl`。
