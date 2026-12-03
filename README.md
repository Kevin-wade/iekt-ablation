# PyKT IEKT 与四个消融模型

本项目沿用 PyKT 的题目级流程。完整 IEKT 和四个消融共用数据预处理、训练循环和预测脚本。每个模型有自己的训练入口。

## 模型与训练入口

| 模型 | 模型文件 | 训练入口 | 设置 |
| --- | --- | --- | --- |
| IEKT | [iekt.py](pykt/models/iekt.py) | [wandb_iekt_train.py](examples/wandb_iekt_train.py) | 完整模型 |
| MovCE | [iekt_ce.py](pykt/models/iekt_ce.py) | [wandb_iekt_ce_train.py](examples/wandb_iekt_ce_train.py) | 移除 CE 和认知策略损失 |
| MovKASE | [iekt_kase.py](pykt/models/iekt_kase.py) | [wandb_iekt_kase_train.py](examples/wandb_iekt_kase_train.py) | 移除 KASE 和获取策略损失 |
| MovRL | [iekt_rl.py](pykt/models/iekt_rl.py) | [wandb_iekt_rl_train.py](examples/wandb_iekt_rl_train.py) | 保留 CE、KASE 前向，移除两个策略梯度损失 |
| MovCK | [iekt_ck.py](pykt/models/iekt_ck.py) | [wandb_iekt_ck_train.py](examples/wandb_iekt_ck_train.py) | 同时移除 CE、KASE 及对应损失 |

四个消融都直接继承 [iekt_ablation.py](pykt/models/iekt_ablation.py) 中的 `IEKTAblation`。每个模型文件只声明 CE、KASE 和策略梯度开关，共享逐题预测、状态更新和损失计算。消融以完整 IEKT 默认的 `reinforce` 为对照，保留的模块均按类别分布采样。完整 IEKT 的 `gumbel_st` 选项只影响完整模型。

## 公共文件用途

| 路径 | 用途 |
| --- | --- |
| [examples/data_preprocess.py](examples/data_preprocess.py) | 接收数据集名称，执行原始数据预处理并生成序列文件。 |
| [examples/wandb_train.py](examples/wandb_train.py) | 读取配置、创建数据加载器和模型，启动训练并保存本次运行配置。 |
| [examples/wandb_predict.py](examples/wandb_predict.py) | 五个模型共用的预测入口。读取训练目录中的模型名，加载最佳权重并评估。 |
| [configs/data_config.json](configs/data_config.json) | 配置数据目录、题目和知识点数量、折号及各序列文件名。 |
| [configs/kt_config.json](configs/kt_config.json) | 存放批大小、训练轮数上限和优化器等公共配置。 |
| [pykt/preprocess/](pykt/preprocess/) | 各数据集的原始格式转换。[`data_proprocess.py`](pykt/preprocess/data_proprocess.py) 分发给对应的数据集处理器，[题级切分脚本](pykt/preprocess/split_datasets_que.py) 生成训练验证集及两种测试序列。 |
| [pykt/datasets/init_dataset.py](pykt/datasets/init_dataset.py) · [que_data_loader.py](pykt/datasets/que_data_loader.py) | 按配置创建训练、验证和测试 DataLoader，并读取题号、知识点、作答结果及掩码。 |
| [pykt/config/config.py](pykt/config/config.py) · [init_model.py](pykt/models/init_model.py) | 注册题目级模型，按模型名创建模型或从训练目录加载权重。 |
| [pykt/models/train_model.py](pykt/models/train_model.py) · [evaluate_model.py](pykt/models/evaluate_model.py) | 执行训练循环、选最佳权重并计算题目级 AUC 和 ACC。 |
| [pykt/models/que_base_model.py](pykt/models/que_base_model.py) · [iekt_utils.py](pykt/models/iekt_utils.py) | 提供题目嵌入、题级模型基类及 IEKT 使用的 GRU 和 MLP。 |
| [pykt/utils/utils.py](pykt/utils/utils.py) | 提供随机种子设置和控制台输出工具。 |
| [requirements.txt](requirements.txt) · [LICENSE](LICENSE) · [.gitignore](.gitignore) | 分别记录依赖、许可和 Git 忽略规则。数据、权重和运行日志保存在本地。 |

## 准备环境

在仓库根目录安装依赖。

```bash
python -m pip install -r requirements.txt
```

把仓库根目录加入 Python 的模块查找路径，再进入 `examples`。后续命令都从该目录运行。

**PowerShell**

```powershell
$env:PYTHONPATH = (Get-Location).Path
Set-Location examples
```

**Linux 或 macOS**

```bash
export PYTHONPATH="$PWD"
cd examples
```

## 准备数据

以 ASSIST2009 为例，把原始 CSV 放在仓库根目录下的 `data/assist2009/skill_builder_data_corrected_collapsed.csv`，然后运行：

```bash
python data_preprocess.py --dataset_name assist2009
```

五个模型共用预处理产物。训练和预测需要以下题目级文件：

| 文件 | 用途 |
| --- | --- |
| `train_valid_sequences_quelevel.csv` | 按折取训练集和验证集。 |
| `test_sequences_quelevel.csv` | 普通独立测试。 |
| `test_window_sequences_quelevel.csv` | 滑动窗口独立测试。 |

已有 PyKT 预处理数据时，可以使用同一套题号、知识点映射生成的三份文件，并在 [data_config.json](configs/data_config.json) 填写对应目录和数据规模。使用其他数据集时，从 [data_preprocess.py](examples/data_preprocess.py) 查看原始文件路径。IEKT 需要数据同时包含题号和知识点。

## 训练

以下命令运行 MovCE。训练其他模型时，换成上表中的对应入口。

```bash
python wandb_iekt_ce_train.py --dataset_name assist2009 --fold 0 --use_wandb 0
```

`--fold 0` 使用第 0 折验证，其他折用于训练。五个模型默认使用种子 42、批大小 256、训练轮数上限 200、Adam 学习率 `1e-3` 和权重衰减 `1e-6`。程序检测到可用的 CUDA 时使用 GPU。

训练按**普通题目级验证 AUC**选择最佳权重。日志中的 `Start training model ... save_dir: ...` 会给出本次训练目录。默认位于 `examples/saved_model/` 下，目录内包含运行配置 `config.json` 和最佳权重 `qid_model.ckpt`。

## 测试

把 `--save_dir` 指向本次训练生成的子目录。五个模型都使用同一条预测命令。

```bash
python wandb_predict.py --save_dir "saved_model/<本次训练的子目录>" --use_wandb 0
```

预测脚本从 `config.json` 读取模型名，用对应权重分别运行两种题目级测试，并将预测明细写入与权重相同的目录。

| 输出指标 | 预测明细 |
| --- | --- |
| `testauc`、`testacc` | `qid_test_predictions.txt`，普通独立测试 |
| `window_testauc`、`window_testacc` | `qid_test_window_predictions.txt`，滑动窗口独立测试 |

计算消融掉点时，完整 IEKT 和四个消融使用同一数据划分、种子和测试方式。当前实验使用普通独立测试的 AUC 和 ACC 计算掉点。

示例使用 `--use_wandb 0` 关闭 W&B。需要记录实验时，先运行 `wandb login`，再使用 `--use_wandb 1`。

## MathCD 数据预处理

支持 Grade3、Math50k、MidMath 三个子集，按原始交互顺序构建 pyKT 学生级五折数据，不使用文本。参见 [预处理说明与验证证据](docs/mathcd_preprocessing.md)。
