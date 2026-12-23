# 机器学习能从随机格点图中识别渗流相变吗？

在二维格点上随机占据一部分位置，直到出现一条从顶部连到底部的路径。这个项目用蒙特卡洛模拟生成样本，再让卷积网络从格点图估计占据概率、贯通概率和贯通簇占比，并尝试定位临界区间。

[生成样本](generate_data.py) · [卷积网络](CNN.py) · [临界点分类](train_cnn_critical_percolation_classifier.py) · [预印本](https://arxiv.org/abs/2101.08928) · [English guide](#english-guide) · [Study and preprint](https://chengshu228.github.io/en/papers/percolation/)

*Machine learning for two-dimensional site percolation. The experiments compare supervised estimates of physical observables with latent representations from autoencoders and PCA.*

## 三个容易混淆的量

| 量 | 如何理解 | 实验入口 |
| --- | --- | --- |
| `p` | 生成格点图时，每个位置被占据的概率 | [估计占据概率](train-cnn-percolation.py) |
| `Π` | 同一 `p` 下，形成上下贯通路径的样本比例 | [估计贯通概率](train-cnn-pi.py) |
| `P` | 贯通簇所占格点比例的样本平均 | [估计贯通簇占比](train-cnn-p.py) |

[数据生成脚本](generate_data.py)默认使用 **28 × 28** 格点，扫描 0.41 至 0.80 的 40 个概率值。它对连通区域编号，再检查第一行与最后一行是否出现相同的非零标签。

## 看哪些实验

- **临界区间与噪声** · 对照[阈值分类](train_cnn_critical_percolation_classifier.py)、[扰动样本](train-cnn-p-noise.py)和[推理脚本](train-cnn-p-inference.py)。
- **低维表示** · 查看 [VAE](train-vae.py)、[条件 VAE](train-cvae.py)、[主成分图](plot-1st-2nd_principal_component.py)与 [K-means](plot-kmeans.py)。预印本中第一主成分与 `p` 显著线性相关，与另外两个序参量的线性相关性不显著。

## 数据与环境

样本生成使用 NumPy、SciPy 和 h5py，网络实验使用 TensorFlow/Keras。同一轮中的 40 个阈值共用一张随机底图，划分训练集与测试集时建议按轮分组。存在多个贯通簇时，该脚本只统计首个贯通标签的面积。生成脚本以覆盖模式保存 `x`、`Pi`、`P`、`per`、`percolation` 等 HDF5 文件。部分训练入口读取 `x_1000`、`P_1000` 等变体。运行前请对照 [utils.py](utils.py) 和[其他生成版本](new_generate_data.py)，核对文件名、标签粒度、样本维度与本地路径。

**Cheng, S.**, He, F., Zhang, H., Zhu, K.-D., & Shi, Y. (2021). Machine learning percolation model [Preprint]. arXiv. [DOI 10.48550/arXiv.2101.08928](https://doi.org/10.48550/arXiv.2101.08928) · [中文研究介绍](https://chengshu228.github.io/papers/percolation/)

## English guide

In [generate_data.py](generate_data.py), each sweep draws one random lattice and thresholds it at 40 probabilities. The default 10,000 retained sweeps produce 400,000 flattened lattices of length 784. The 50 warm-up sweeps are excluded.

- For a small check, work in a copy, set `sweeps = 2` and `relax = 0`, and direct output to an empty directory. The HDF5 writer opens files in overwrite mode. Expect `x` to have shape `(80, 784)` and `Pi` and `P` to each have 40 entries under the key `elem`.
- `Pi` counts top-to-bottom connections. When several clusters span the grid, this generator uses the first matching label for `P`. Keep the 40 thresholds from a single random draw together when splitting by sweep.

Check the [training loader](utils.py) against the chosen generator before starting a long run. Some variants expect different filenames and label shapes.
