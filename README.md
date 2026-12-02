# PyKT IEKT 与四个消融模型

使用本地 PyKT 的目录布局。完整模型 [iekt.py](pykt/models/iekt.py)、公用预处理入口、题级数据加载、模型基类和两份 JSON 参数文件直接复制自本地。五个模型由 [init_model.py](pykt/models/init_model.py) 按 `model_name` 创建。

| 模型名 | 模型文件 | 训练入口 |
| --- | --- | --- |
| `iekt` | [iekt.py](pykt/models/iekt.py) | [wandb_iekt_train.py](examples/wandb_iekt_train.py) |
| `iekt_ce` | [iekt_ce.py](pykt/models/iekt_ce.py) | [wandb_iekt_ce_train.py](examples/wandb_iekt_ce_train.py) |
| `iekt_kase` | [iekt_kase.py](pykt/models/iekt_kase.py) | [wandb_iekt_kase_train.py](examples/wandb_iekt_kase_train.py) |
| `iekt_rl` | [iekt_rl.py](pykt/models/iekt_rl.py) | [wandb_iekt_rl_train.py](examples/wandb_iekt_rl_train.py) |
| `iekt_ck` | [iekt_ck.py](pykt/models/iekt_ck.py) | [wandb_iekt_ck_train.py](examples/wandb_iekt_ck_train.py) |

四个消融训练入口由 PyKT 的 `wandb_iekt_train.py` 复制而来，只改默认模型名。五个模型共用 [wandb_predict.py](examples/wandb_predict.py)，沿用 PyKT 的命令行参数，并根据 `--save_dir` 下 `config.json` 中的模型名加载对应权重。训练使用 PyKT 的 Adam `weight_decay=1e-6`，预测分别输出普通和滑动窗口测试结果。

## 源码对照

模型接入从 [题级模型列表](pykt/config/config.py)、[模型创建分支](pykt/models/init_model.py) 和 [训练优化器分支](examples/wandb_train.py) 开始。独立目录保留了本地 PyKT 的题级 DataLoader 创建方式、训练循环和评估逻辑。模型输入在进入原版 IEKT 前统一移动到模型设备，无时间戳数据补齐题级基类所需字段。

## 运行

在项目根目录准备依赖和数据，然后进入 `examples` 运行。以下以 PowerShell、ASSIST2009 和 MovCE 为例。

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = (Get-Location).Path
Set-Location examples
python data_preprocess.py --dataset_name assist2009
python wandb_iekt_ce_train.py --dataset_name assist2009 --fold 0 --use_wandb 0
python wandb_predict.py --save_dir "saved_model/<本次训练的目录>" --use_wandb 0
```

五个模型共用 [data_preprocess.py](examples/data_preprocess.py)。原始文件按脚本中的 PyKT 路径放置。如果已有 PyKT 题级序列，按 [data_config.json](configs/data_config.json) 放置训练验证、普通测试和滑动窗口测试文件即可。IEKT 数据需要同时包含题号和知识点。

预处理在本地执行。训练和预测默认启用 W&B，账号凭据通过 `wandb login` 提供。训练和预测可以分别用 `--use_wandb 0` 关闭记录。
