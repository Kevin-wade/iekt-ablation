# MathCD → pyKT 题级知识追踪数据

使用官方 v1.0.0 三个独立子集，不读取文本作为特征。官方数据：https://github.com/ai4ed/MathCD/releases/tag/v1.0.0

将 ZIP 解压，使项目中存在 `data/MathCD/Grade3/raw/`、`data/MathCD/Grade3/mapping/`，Math50k、MidMath 同理。不要将三个子集的整数 ID 混合。

在项目根目录、已激活 Python 环境时执行：

```bash
cd examples
PYTHONPATH=.. python -u data_preprocess.py --dataset_name mathcd_grade3 --question_only
PYTHONPATH=.. python -u data_preprocess.py --dataset_name mathcd_math50k --question_only
PYTHONPATH=.. python -u data_preprocess.py --dataset_name mathcd_midmath --question_only
```

适配器位于 `pykt/preprocess/mathcd_preprocess.py`，由原有 `process_raw_data` 分发，输出标准六行 `data.txt`，交给原有题级划分器处理。输出分别位于 `data/mathcd_grade3/`、`data/mathcd_math50k/`、`data/mathcd_midmath/`。配置自动写入 `configs/data_config.json`。

## 字段契约与协议

- `student_id` → `uid`；`exercise_id` → `questions`；`correct` → `responses`；不使用表示选项字母的 `response`。
- 知识点来自官方 Q 矩阵，通过官方 ID 映射连接 raw 中的匿名 token。多知识点用 pyKT 原有下划线格式，不拆成重复作答。
- 学生内按 `interaction_order` 排序，核验与 timestamp 单调一致。时间编码为从无时区 1970-01-01 起的毫秒，不假定原始时区，不随运行机器时区变化。
- 无作答耗时：六行格式的耗时行为 `NA`，最终 CSV 不生成 `usetimes`。不制造时间、正误或知识点。
- 最终普通题级序列 CSV 字段严格为 `fold,uid,questions,concepts,responses,timestamps,selectmasks`，辅助排序字段与文本不进入模型输入。
- 复用 pyKT 的学生级约 80/20 划分；训练学生分为五个互斥验证折，测试 fold=-1。划分固定种子 1024（pyKT 原有实现）；训练种子仍默认为 42。每个学生的完整记录只属于一个集合。
- **这不是 MathCD 官方认知诊断划分**：官方按学生内交互随机分割。此处将 raw 重新构造成 KT 协议，结果不可当作官方 CD 基准结果报告。
- 默认 maxlen=200、min_seq_len=3。标准 pyKT 处理会舍弃不足三条的序列尾段，其余 pad=-1。Math50k 本次因此舍弃 2 条尾段交互；raw→data.txt 零丢失。不要把这种正常截断称为无损训练。

数据检查错误时直接报错，不做无声去重、补值或替代映射。原始数据保留以便复核。

## 本地验证证据

`docs/mathcd_validation.json` 记录三个完整子集的统计、五折人数及生成 CSV 的 SHA-256。官方 ZIP 的 SHA-256 为 `44ef0cec9b531766cea78bc0a23af6c94f19d1a55c70db7fc442b718e7fdea62`。

可在项目根目录复跑：

```bash
python tests/test_mathcd_preprocess.py data/MathCD /tmp/mathcd_validation.json
python -m unittest discover -s tests -p test_mathcd_validation.py
```

完整验证使用临时目录和临时配置，不覆盖现有数据/训练结果。验证包含：逐学生反向 ID 映射与 raw 全序列核对、Q 矩阵集合一致、二值标签、总记录守恒、五折互斥和测试隔离、标准字段、200 长度与 padding、尾段舍弃统计、六个集合的真实 KTQueDataset 加载、一个临时 IEKT 批次前向/反向有限值、两次生成全部五类 CSV 的哈希一致。错误输入测试覆盖非法正误、重复顺序、缺失 ID 映射、重复作答对、顺序与时间冲突。测试通过是针对官方 v1.0.0 的可复验证据，不是对任意未来版本的保证。

训练使用现有模型入口，例如在 examples 下运行 `python wandb_iekt_train.py --dataset_name mathcd_grade3 --fold 0 --use_wandb 0`。配置由预处理自动生成，不需要手填题目或知识点数量。

验证报告来自作者本地已验证版本（含流式输出优化），保留其源码指纹供追溯；本次提交未包含 MPS、批量实验记录或流式优化功能。
