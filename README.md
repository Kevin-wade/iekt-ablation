# PyKT IEKT 与消融模型

本项目沿用 PyKT 的题目级流程。完整 IEKT 和六个消融共用数据预处理、训练循环和预测脚本。每个模型有自己的训练入口。

## 模型与训练入口

| 模型 | 模型文件 | 训练入口 | 设置 |
| --- | --- | --- | --- |
| IEKT | [iekt.py](pykt/models/iekt.py) | [wandb_iekt_train.py](examples/wandb_iekt_train.py) | 完整模型 |
| MovCE | [iekt_ce.py](pykt/models/iekt_ce.py) | [wandb_iekt_ce_train.py](examples/wandb_iekt_ce_train.py) | 移除 CE 和认知策略损失 |
| MovKASE | [iekt_kase.py](pykt/models/iekt_kase.py) | [wandb_iekt_kase_train.py](examples/wandb_iekt_kase_train.py) | 移除 KASE 和获取策略损失 |
| MovRL | [iekt_rl.py](pykt/models/iekt_rl.py) | [wandb_iekt_rl_train.py](examples/wandb_iekt_rl_train.py) | 保留 CE、KASE 前向，移除两个策略梯度损失 |
| MovCK | [iekt_ck.py](pykt/models/iekt_ck.py) | [wandb_iekt_ck_train.py](examples/wandb_iekt_ck_train.py) | 同时移除 CE、KASE 及对应损失 |

四个原始消融继承 [iekt_ablation.py](pykt/models/iekt_ablation.py) 中的 `IEKTAblation`。每个模型文件只声明 CE、KASE 和策略梯度开关，共享逐题预测、状态更新和损失计算。消融以完整 IEKT 默认的 `reinforce` 为对照，保留的模块均按类别分布采样。完整 IEKT 的 `gumbel_st` 选项只影响完整模型。

## 公共文件用途

| 路径 | 用途 |
| --- | --- |
| [examples/data_preprocess.py](examples/data_preprocess.py) | 接收数据集名称，执行原始数据预处理并生成序列文件。 |
| [examples/wandb_train.py](examples/wandb_train.py) | 读取配置、创建数据加载器和模型，启动训练并保存本次运行配置。 |
| [examples/wandb_predict.py](examples/wandb_predict.py) | 所有模型共用的预测入口。读取训练目录中的模型名，加载最佳权重并评估。 |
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

使用 [MathCD v1.0.0 官方数据](https://github.com/ai4ed/MathCD/releases/tag/v1.0.0)，Grade3、Math50k、MidMath 分别处理，不混合各自的学生、题目和知识点 ID。暂不使用文本特征。

将数据包解压到仓库的 `data/` 下，保留以下目录结构（三个子集结构相同）：

```text
data/MathCD/Grade3/
├── raw/grade_3_data_en.csv
└── mapping/
    ├── id_mapping.json
    └── q_matrix.csv
```

Math50k 的原始文件为 `raw/grade_4_5_data.csv`，MidMath 为 `raw/grade_7_data.csv`。在已激活 Python 环境的仓库根目录运行：

```bash
cd examples
PYTHONPATH=.. python -u data_preprocess.py --dataset_name mathcd_grade3 --question_only
PYTHONPATH=.. python -u data_preprocess.py --dataset_name mathcd_math50k --question_only
PYTHONPATH=.. python -u data_preprocess.py --dataset_name mathcd_midmath --question_only
```

`examples/data_preprocess.py` 通过 `pykt/preprocess/data_proprocess.py` 调用 `pykt/preprocess/mathcd_preprocess.py`，生成标准六行 `data.txt`，再由原有题级切分脚本生成序列。`--question_only` 仅生成 IEKT 使用的题级文件。默认 `--min_seq_len 3 --maxlen 200 --kfold 5`。

输出分别保存在 `data/mathcd_grade3/`、`data/mathcd_math50k/` 和 `data/mathcd_midmath/`；数据规模、映射及文件路径自动写入 `configs/data_config.json`。在上述 examples 目录中训练，例如：

```bash
python wandb_iekt_train.py --dataset_name mathcd_grade3 --fold 0 --seed 42 --batch_size 256 --use_wandb 0
```

### 字段

| MathCD 来源 | pyKT 字段或用途 |
| --- | --- |
| `student_id` | 经 ID 映射生成 `uid` |
| `exercise_id` | 经 ID 映射生成 `questions` |
| `correct` | 二值 `responses`；不使用表示选项字母的 `response` |
| `mapping/q_matrix.csv` 的 `kc_ids` | `concepts`；一题多个知识点用下划线连接，不重复该次作答 |
| `interaction_order` | 学生内排序依据，不进入训练 CSV |
| `timestamp` | `timestamps`；与交互顺序核对，并编码为无时区 1970-01-01 起的毫秒，不随机器时区改变 |

普通题级序列 CSV 使用 `fold,uid,questions,concepts,responses,timestamps,selectmasks`。文本、难度等不进入模型输入。原始数据没有作答耗时，六行中间格式用 `NA` 表示，最终 CSV 不生成 `usetimes`，不编造耗时。

### 划分协议

从 raw 恢复每位学生的完整时间序列，复用 pyKT 的学生级约 80/20 训练测试划分。训练学生再分为五个互斥折（0–4），测试学生的 `fold=-1`；同一学生不跨训练、验证或测试集合。数据划分沿用 pyKT 固定种子 1024，模型训练默认种子为 42。

这与 MathCD 官方按学生内交互随机划分的认知诊断协议不同，实验应明确标注为 MathCD 的 KT 划分，不直接与官方 CD 指标比较。序列默认按 200 截断，不足三条的尾段按 pyKT 规则舍弃，其余位置填充 -1。非法标签、缺失映射、重复作答对、缺失或重复顺序及时间顺序冲突会报错，不静默补值或去重。

## Junyi2015 约 70 万条完整学生历史样本

名称为 `junyi2015_700k`，与全量 `junyi2015`、本地中间样本 `junyi2015_7k` 分开。它不是 IEKT 作者使用的 Kaggle Junyi 原样本。

来源：本地 pyKT 清洗后的 Junyi2015 → 筛选有效作答严格超过 10 条的 121,056 名学生 → 按字符串学生 ID 排序、种子 42 随机抽取 7,000 人（1,505,248 条交互）→ 将这些学生按 ID 排序后用种子 42 洗牌，选取累计交互数最接近 700,000 的随机排列前缀。最终为 **3,365 名学生、699,782 条交互**。保留选中学生的全部清洗后历史与原顺序，未随机删除学生内部交互，也未截断历史来凑条数。

样本位于 `data/junyi2015_700k/data.txt.gz`（pyKT 标准六行格式）。题目、知识点、标签、时间和耗时继承原 pyKT 清洗结果，具体题目与知识点规模由后续预处理自动统计。名称转义和时间单位亦继承现有清洗流程，没有重解释时间或另造映射。

**此交付仅包含固定样本，尚未划分训练、验证或测试折。** 不需要全量原始数据即可从此样本继续处理。确定实验划分后，在仓库根目录运行：

```bash
cd examples
PYTHONPATH=.. python -u data_preprocess.py --dataset_name junyi2015_700k --question_only
```

这条命令将解压固定样本到同目录的 `data.txt`，然后按 pyKT 原有流程生成题级序列并更新 `configs/data_config.json`：学生级约80/20训练测试划分、训练部分五折，划分种子1024，默认maxlen=200、min_seq_len=3。普通序列CSV字段为 `fold,uid,questions,concepts,responses,timestamps,usetimes,selectmasks`，不足三条的尾段按原流程舍弃。

独立采样脚本为 `pykt/preprocess/junyi2015_700k_preprocess.py`，不改动全量版的 `junyi2015_preprocess.py`。如本地已有中间7千人样本，可在仓库根目录复现：

```bash
python -m pykt.preprocess.junyi2015_700k_preprocess --source data/junyi2015_7k/data.txt --output /tmp/junyi2015_700k_data.txt --count 700000 --seed 42
```

Junyi2015 原始使用条件：禁止商业使用；发表研究请引用 Chang、Hsu、Chen, “Modeling Exercise Relationships in E-Learning: A Unified Approach”, EDM 2015。完整原始授权与字段说明位于 `data/junyi2015_700k/README.source.txt`，不套用其他 Junyi 版本的许可。原始镜像：https://base.ustc.edu.cn/data/JunyiAcademy_Math_Practicing_Log/junyi.rar 。

## EdNet 约32.6万条完整历史样本

数据集名称为 `ednet_326k`，替换此前共享的百万条 `ednet_4702` 样本，避免误用。最终为 **1,426 名学生、326,550 条有效交互**（目标326,267条，差283条）。**每位学生有效作答严格超过10条，每道题保留1–7个官方知识点条目，完整保留所选学生的有效历史和原有时序。** 不在学生内部抽取交互，也不截断来凑精确条数。

采样过程：官方EdNet-KT1文件按数字学生ID排序，以种子42洗牌，过滤后选取前4,702名合格学生；再将这批学生按字符串ID排序、种子42洗牌，选择累计交互数最接近326,267的排列前缀。最终学生人数少于论文4,702人，不是作者未公开原名单的复现。该过程可确定性复现，不反复更换种子挑选满意样本。

使用contents/questions.csv的正确答案与知识点；排除缺失映射、无有效知识点、非a–d作答及无效时间/耗时。标签由作答与正确答案比较得到；按timestamp排序，同时间按源文件行序排序；时间和耗时均为原始毫秒。官方重复知识点条目保持不变，不静默改写注释。

固定样本位于 `data/ednet_326k/data.txt.gz`。六行格式为学生ID与长度、题号、知识点、二值正误、时间戳、耗时。**本次仅提供固定样本，未划分折。** 同门不需要下载全量KT1，在仓库根目录执行以下命令才会生成题级五折文件：

```bash
cd examples
PYTHONPATH=.. python -u data_preprocess.py --dataset_name ednet_326k --question_only
python wandb_iekt_ce_train.py --dataset_name ednet_326k --fold 0 --seed 42 --batch_size 256 --use_wandb 0
```

入口由 `data_proprocess.py` 分发到 `ednet_326k_preprocess.py`，只解压已确定的样本，再由原有pyKT切分脚本生成训练数据。默认学生级约80/20训练测试划分、五折验证、划分种子1024、maxlen=200、min_seq_len=3；普通题级CSV字段为 `fold,uid,questions,concepts,responses,timestamps,usetimes,selectmasks`。配置自动更新，短尾过滤和padding沿用pyKT。原有本地 `ednet` 旧预处理数据保留。

从完整原始数据复现时，在仓库根目录运行：

```bash
python -m pykt.preprocess.ednet_326k_preprocess --source data/ednet --output /tmp/ednet_326k_data.txt --seed 42
```

原始数据与归属：https://github.com/riiid/ednet 。EdNet数据为 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，用于非商业研究；请引用Choi et al., “EdNet: A Large-Scale Hierarchical Dataset in Education”, 2019, https://arxiv.org/abs/1912.03072 。本样本经过筛选、抽样和六行格式转换。

## 共享已预处理的 ASSIST 与 MathCD 数据

仓库的 `data/preprocessed/` 提供以下固定数据包，保留本地实验实际使用的 ID 映射、五折划分和普通测试集：

- `assist2009.tar.gz`
- `assist2012.tar.gz`
- `mathcd_grade3.tar.gz`
- `mathcd_math50k.tar.gz`
- `mathcd_midmath.tar.gz`

每包只含 `keyid2idx.json`、`train_valid_quelevel.csv`、`train_valid_sequences_quelevel.csv`、`test_quelevel.csv`、`test_sequences_quelevel.csv`。不含滑动窗口、概念级文件、原始数据、缓存或训练结果。`configs/data_config.json` 已同步这些题级数据的维度与路径。五折、长度200、最短长度3的设置保持不变。

在仓库根目录解压需要的数据包，例如：

```bash
tar -xzf data/preprocessed/assist2009.tar.gz -C data
tar -xzf data/preprocessed/assist2012.tar.gz -C data
tar -xzf data/preprocessed/mathcd_grade3.tar.gz -C data
tar -xzf data/preprocessed/mathcd_math50k.tar.gz -C data
tar -xzf data/preprocessed/mathcd_midmath.tar.gz -C data
```

解压会写入同名数据目录；若已有自己处理的版本，请先另存该目录。复用此数据包后不要再运行 raw 预处理，否则可能覆盖现有文件。训练仍使用各模型原入口，例如进入 examples 后：

```bash
PYTHONPATH=.. python wandb_iekt_ce_train.py --dataset_name assist2009 --fold 0 --seed 42 --batch_size 256 --use_wandb 0
```

普通测试必须显式选择 `--split test`，以免默认的 both 模式要求未提供的滑动窗口文件：

```bash
PYTHONPATH=.. python wandb_predict.py --save_dir saved_model/具体训练目录 --bz 256 --use_wandb 0 --split test
```

该选项仅控制加载/评估哪些测试文件，不改模型预测、掩码或指标计算。普通测试对应我们此前本地实验的口径。

数据来源与归属：ASSIST2009、ASSIST2012 来自 [ASSISTments 官方数据](https://sites.google.com/site/assistmentsdata/home)；MathCD 来自 [ai4ed/MathCD v1.0.0](https://github.com/ai4ed/MathCD/releases/tag/v1.0.0)，按其 CC BY 4.0 许可共享并归属原作者。此处仅做格式转换、ID映射和KT学生级划分，MathCD划分与官方CD交互划分不同。使用数据时请遵守原数据来源的使用条件，并引用对应数据集文献。

## 联合消融：移除 CE + RL 或 KASE + RL

`w/o` 表示移除。以下两组复用现有消融基类，不改变预处理、预测和状态更新公式。

| 表格名称 | 模型参数 | 实现 | 训练入口 |
|---|---|---|---|
| IEKT w/o (CE + RL) | `iekt_ce_rl` | `pykt/models/iekt_ce_rl.py` | `examples/wandb_iekt_ce_rl_train.py` |
| IEKT w/o (KASE + RL) | `iekt_kase_rl` | `pykt/models/iekt_kase_rl.py` | `examples/wandb_iekt_kase_rl_train.py` |

前者在 w/o CE 的基础上关闭 KASE 的策略梯度损失；后者在 w/o KASE 的基础上关闭 CE 的策略梯度损失。两组均只用预测交叉熵训练。剩余模块仍按概率离散采样向量，向量内容可通过预测损失学习；离散选择不可微且不再有策略梯度，选择网络参数不更新。不是用均值向量、最大概率选择或 Gumbel 替换。

从项目根目录进入 `examples`，例如 ASSIST2009 五折训练（CUDA 可用时自动使用 CUDA，否则使用 CPU）：

```bash
cd examples
for fold in 0 1 2 3 4; do
  PYTHONPATH=.. python -u wandb_iekt_ce_rl_train.py --dataset_name assist2009 --fold "$fold" --seed 42 --batch_size 256 --num_epochs 200 --use_wandb 0
done
```

另一组将入口替换为 `wandb_iekt_kase_rl_train.py`。`--dataset_name` 可改为已预处理的数据集名称，沿用同一划分。默认配置与原消融一致，五折轮流作验证集，按最佳验证 AUC 保存权重。

训练后对每个训练目录运行普通题目级测试，不加载滑动窗口：

```bash
PYTHONPATH=.. python -u -c '
from pykt.utils import set_seed
from wandb_predict import main
set_seed(42)
main(dict(save_dir="saved_model/具体训练目录", split="test", bz=256, use_wandb=0))
'
```

最终汇报五个模型检查点在同一独立测试集上的 AUC、ACC 均值与样本标准差（ddof=1）。
