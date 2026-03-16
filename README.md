
# 3D_DpPIGNN_v1

## 项目简介
## Project Overview
这是我们研究中用于 3D 空间场预测的物理信息神经网络（DpPIGNN）代理模型的部分原始数据集和测试结果。
This is part of the original data set and test results of the Physics-Informed Neural Network (DpPIGNN) proxy model for 3D spatial field prediction in our research.

论文的手稿正在修订，在正式出版后将提供索引。
The manuscript of the paper is being revised and will be indexed after its official publication.

该框架旨在处理具有复杂几何分布的多维空间数据，通过结合图神经网络（GNN）与隐式物理约束，实现对系统状态的高精度模拟。
The framework is designed to process multidimensional spatial data with complex geometric distributions, achieving high-precision simulation of system states by combining Graph Neural Networks (GNN) and implicit physical constraints.


## 核心流程
## Core Pipeline

### 1. 数据过滤与几何预处理
### 1. Data Filtering and Geometric Preprocessing

系统首先对原始 CSV 数据进行空间边界裁剪和异常值过滤。
The system first performs spatial boundary cropping and outlier filtering on the raw CSV data.

通过配置不同的轴向比例参数，可以自动化地提取特定的空间研究区域。
By configuring different axial ratio parameters, specific spatial research areas can be automatically extracted.

### 2. 二进制序列化存储
### 2. Binary Serialization Storage

为了提高大规模数据的读取效率，代码将文本格式的数据转换为 HDF5 或自定义的 `.bin` 二进制令牌。
To improve the reading efficiency of large-scale data, the code converts text-format data into HDF5 or customized `.bin` binary tokens.

在此过程中，所有特征列名均被重命名为抽象标签，以确保原始物理语义的脱敏。
During this process, all feature column names are renamed to abstract labels to ensure the desensitization of original physical semantics.

### 3. 动态拓扑构建
### 3. Dynamic Topology Construction

利用最近邻算法（k-NN），系统根据空间坐标点建立点与点之间的连接关系。
Using the k-Nearest Neighbors (k-NN) algorithm, the system establishes connection relationships between points based on their spatial coordinates.

这种拓扑映射将离散的采样点转化为图结构，为后续的图卷积操作提供基础。
This topology mapping transforms discrete sampling points into a graph structure, providing a foundation for subsequent graph convolution operations.

### 4. 集成模型架构
### 4. Integrated Model Architecture

内置的 `IntegratedCoreModel` 包含一个信号转换编码器和双分支拓扑传播网络。
The built-in `IntegratedCoreModel` includes a signal transform encoder and a dual-branch topology propagation network.

该架构通过多层图卷积层捕捉空间特征，并使用全连接块进行深层特征融合。
The architecture captures spatial features through multiple graph convolutional layers and uses fully connected blocks for deep feature fusion.

### 5. 物理正则化训练
### 5. Physically Regularized Training

在训练循环中，系统可以激活隐式约束算子。
In the training loop, the system can activate implicit constraint operators.

通过计算预测输出对空间坐标的自动微分，引入系统残差作为正则化项，使预测结果符合潜在的物理规律。
By calculating the automatic differentiation of the predicted output with respect to spatial coordinates, system residuals are introduced as regularization terms to ensure the predictions conform to underlying physical laws.

---

## 使用说明
## Usage Instructions

### 环境配置
### Environment Setup

运行该代码需要安装 PyTorch、PyTorch Geometric、Pandas 以及 H5py 等主流深度学习库。
Running this code requires the installation of major deep learning libraries such as PyTorch, PyTorch Geometric, Pandas, and H5py.

### 运行步骤
### Execution Steps

1. 将原始数据放入输入目录。
Place the raw data into the input directory.
2. 运行 `run_batch_geometry_filter` 进行数据清洗。
Run `run_batch_geometry_filter` for data cleaning.
3. 运行 `run_dataset_pipeline` 生成训练用的二进制文件。
Run `run_dataset_pipeline` to generate binary files for training.
4. 启动主优化循环进行模型训练。
Start the main optimization cycle for model training.

## 注意事项
## Notes

* **脱敏处理**：在公开数据前，系统会自动移除列名中的物理含义（如压力、速度等）。
* **Data Masking**: Before making data public, the system automatically removes physical meanings (e.g., pressure, velocity) from column names.
* **计算开销**：由于涉及二阶导数计算，建议在具备高性能 GPU 的环境下运行。
* **Computational Cost**: As high-order derivative calculations are involved, it is recommended to run the code in an environment with high-performance GPUs.

请根据您的显存容量、计算规模以及物理约束的复杂度进行参数设置。
Please set parameters according to your VRAM capacity, computational scale, and the complexity of physical constraints.

本研究采用的 Python 库和版本在 **requirements.txt** 中。
The Python libraries and versions used in this study are listed in **requirements.txt**.

官方的库可能会被更新导致代码中特定的微分算子报错，请根据官方版本选择合适的库进行安装。
The official library may be updated, resulting in code errors for specific differential operators; please select the appropriate library to install according to the official version.

完成数据空间编码、模型架构配置、环境配置后，运行 **train.py** 开始基于物理信息的代理模型训练。
After completing spatial encoding, model architecture configuration, and environment setup, run **train.py** to start the training of the physics-informed proxy model.

当前的库环境要求（部分核心库）：
Current library requirements (Core Packages):

Package                      Version

---

Package                      Version
---------------------------- ---------------


colorama                     0.4.6
dash-core-components         2.0.0
fitz                         0.0.1.dev2
graphviz                     0.20.3
grpcio                       1.64.1
itsdangerous                 2.2.0
jedi                         0.19.1
lmdb                         1.6.2
looseversion                 1.3.0
lxml                         5.2.2
Markdown                     3.6
MarkupSafe                   2.1.3
matplotlib                   3.7.5
nbformat                     5.10.4
nest-asyncio                 1.6.0
numpy                        1.24.4
numpy-stl                    3.1.2
oauthlib                     3.2.2
open3d                       0.18.0
opencv-python                4.9.0.80
openpyxl                     3.1.5
opt-einsum                   3.3.0
packaging                    24.0
pandas                       2.0.3
parso                        0.8.4
pytz                         2024.1
PyWavelets                   1.4.1
pywin32                      308
pyxnat                       1.6.2
PyYAML                       6.0.2
rasterio                     1.3.10
sniffio                      1.3.1
snuggs                       1.4.7
stack-data                   0.6.3
starlette                    0.37.2
sympy                        1.12
tb-nightly                   2.14.0a20230808
tenacity                     9.0.0
tensorboard                  2.13.0
tensorboard-data-server      0.7.2
tensorboardX                 2.6.2.2
tensorflow                   2.13.0
tensorflow-estimator         2.13.0
tensorflow-intel             2.13.0
tensorflow-io-gcs-filesystem 0.31.0
termcolor                    2.4.0
threadpoolctl                3.5.0
tifffile                     2023.7.10
tomli                        2.2.1
torch                        2.2.1+cu118
torch-fidelity               0.3.0
torchaudio                   2.0.0
torchvision                  0.15.0
trimesh                      4.6.4
typing_extensions            4.12.2
tzdata                       2024.1
urllib3                      2.2.1
uvicorn                      0.29.0
wcwidth                      0.2.13
Werkzeug                     3.0.3
wheel                        0.43.0
widgetsnbextension           4.0.13
