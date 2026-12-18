# PTB-XL 十二导联 ECG 五标签分类

这是一个可直接运行的 PyTorch 参考实现，对应课程任务书要求：使用 PTB-XL v1.0.3 的 100 Hz 波形，将官方 SCP 诊断代码映射为 `NORM, MI, STTC, CD, HYP` 五个诊断超类，并完成多标签分类、验证集阈值选择、测试集评估与错误案例分析。

固定标签顺序在整个项目中始终为：

| 顺序 | 标签 | 含义 |
| ---: | --- | --- |
| 1 | `NORM` | 正常心电图 |
| 2 | `MI` | 心肌梗死 |
| 3 | `STTC` | ST-T 改变 |
| 4 | `CD` | 传导异常 |
| 5 | `HYP` | 肥厚相关异常 |

## 数据与实验规则

- 数据版本：PTB-XL v1.0.3，波形采样率 100 Hz，每条记录 1000 个采样点、12 个导联。
- 标签构建：解析 `ptbxl_database.csv` 的 `scp_codes`；仅使用 `scp_statements.csv` 中 `diagnostic=1` 且 `diagnostic_class` 属于上述五类的 SCP 代码。
- 数据划分：官方 `strat_fold=1–8` 训练、`9` 验证、`10` 测试。
- 患者隔离：预处理脚本会检查三个集合的患者交集；发现患者泄漏时拒绝继续。
- 归一化：12 个导联分别拟合均值和标准差，统计量只来自 fold 1–8。测试集不参与归一化或阈值选择。
- 阈值：每个标签在验证集上独立最大化 F1，并固定后用于测试集。
- 模型：紧凑的一维残差 CNN，输入形状 `12 × 1000`，输出 5 个 logits，以 `BCEWithLogitsLoss` 训练。
- 对照实验：通过 `--class-weighting none|sqrt|inverse` 和 `--no-augment` 改变类别权重与数据增强。

项目不包含、也不应上传 PTB-XL 原始波形。`data/` 目录只用于本地数据，提交包中应排除该目录和派生缓存。

## 目录结构

```text
ptbxl_ecg_project/
├─ configs/
├─ data/ptbxl/                 # 本地数据，不提交
│  ├─ ptbxl_database.csv
│  ├─ scp_statements.csv
│  └─ records100/
├─ outputs/                    # 统计、缓存、模型和结果
├─ scripts/
│  ├─ run_pipeline.ps1
│  └─ smoke_test.ps1
├─ src/ptbxl_ecg/
│  ├─ data.py                  # 标签映射、患者检查、归一化、缓存
│  ├─ eda.py                   # 数据探索
│  ├─ models.py                # ECGResNet1D
│  ├─ metrics.py               # 多标签指标与阈值
│  ├─ prepare.py               # 数据预处理入口
│  ├─ train.py                 # 训练、验证、测试与错误案例
│  ├─ predict.py              # 对官方划分输出预测
│  └─ demo.py                  # 合成数据可运行性自检
├─ tests/test_smoke.py
├─ pyproject.toml
└─ requirements.txt
```

## 环境安装

建议 Python 3.10–3.13。先在官方 PyTorch 索引选择对应平台安装 PyTorch，再安装本项目：

```powershell
cd D:\医学人工智能\ptbxl_ecg_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# CUDA 12.8 示例；CPU 或其他 CUDA 版本请按 pytorch.org 替换索引
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch
python -m pip install -e .
```

若使用纯 CPU：

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install -e .
```

## 获取官方数据

从 PhysioNet 获取 PTB-XL v1.0.3，并将内容放入 `data/ptbxl`：

```powershell
Invoke-WebRequest `
  -Uri "https://physionet.org/content/ptb-xl/get-zip/1.0.3/" `
  -OutFile "ptb-xl-1.0.3.zip"
Expand-Archive -Path "ptb-xl-1.0.3.zip" -DestinationPath "data\ptbxl"
```

最终应存在：

```text
data/ptbxl/ptbxl_database.csv
data/ptbxl/scp_statements.csv
data/ptbxl/records100/00000/00001_lr.hea
data/ptbxl/records100/00000/00001_lr.dat
```

## 运行

一键执行数据探索、预处理和训练：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_pipeline.ps1 `
  -DataDir "data\ptbxl" `
  -CacheDir "outputs\cache" `
  -RunDir "outputs\runs\resnet1d_weighted" `
  -Epochs 20
```

分步命令：

```powershell
$env:PYTHONPATH = "$PWD\src"

python -m ptbxl_ecg.eda `
  --data-dir data\ptbxl `
  --output-dir outputs\eda

python -m ptbxl_ecg.prepare `
  --data-dir data\ptbxl `
  --cache-dir outputs\cache

python -m ptbxl_ecg.train `
  --cache-dir outputs\cache `
  --run-dir outputs\runs\resnet1d_weighted `
  --epochs 20 `
  --batch-size 64 `
  --class-weighting sqrt
```

类别权重对照实验示例：

```powershell
python -m ptbxl_ecg.train `
  --cache-dir outputs\cache `
  --run-dir outputs\runs\resnet1d_unweighted `
  --epochs 20 `
  --class-weighting none `
  --no-augment
```

重新生成测试集预测：

```powershell
python -m ptbxl_ecg.predict `
  --data-dir data\ptbxl `
  --split test `
  --checkpoint outputs\runs\resnet1d_weighted\best_model.pt `
  --output outputs\runs\resnet1d_weighted\test_predictions.csv
```

## 离线网页演示

`demo_web/index.html` 是一个不需要后端、不需要联网的单文件演示页。直接双击即可：

```powershell
start .\demo_web\index.html
```

页面内置 11 条真实测试病例，包含 6 条预测完全一致的典型病例和 5 条错误预测案例。每条病例可以直观看到：

- 原始 12 导联、10 秒波形；
- 五个标签的真实状态、模型概率和验证集阈值；
- 正确检出、漏报、误报等状态；
- 完整测试集的 Macro/Micro 指标、方案对比和标签阳性率。

如果重新训练并希望更新网页中的病例与指标，在已准备好真实数据和输出文件后运行：

```powershell
python scripts\build_web_demo.py
```

生成的 `demo_web/index.html` 会自包含数据和图形代码，因此可以直接复制给其他电脑离线演示。

## 不依赖数据集的自检

以下命令生成完全随机的合成 ECG，仅验证模型前向、反向传播、数据加载与指标代码可以运行。其数值不能作为 PTB-XL 实验结果引用。

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m unittest discover -s tests -v
python -m ptbxl_ecg.demo --output-dir outputs\demo_verification
```

## 结果文件

`outputs/eda/`：

- `eda_summary.json`：病历数、患者数、五类阳性数、共现、划分与患者隔离检查。
- `label_distribution.csv`、`label_cooccurrence.csv`、`fold_summary.csv`。
- `label_distribution.png`、`label_cooccurrence.png`、`fold_label_distribution.png`。

`outputs/runs/<run_name>/`：

- `best_model.pt`：验证集 macro-AUROC 最优权重。
- `thresholds.json`：验证集选出的逐标签阈值。
- `test_metrics.json`、`per_class_metrics.csv`、`average_metrics.csv`。
- `test_predictions.npz`：测试集概率、真值与阈值。
- `misclassified_cases.csv`：按错误标签数和置信度偏差排序的错误案例。
- `training_history.csv`、`roc_pr_curves.png`、`test_metric_bars.png`、`run_summary.json`。
- `normalizer.json`：仅由训练集拟合的导联归一化参数。

## 已训练模型与提交包内路径

课程提交包不会包含原始 ECG 数据，但会附上主方案与对照模型的权重、归一化参数、验证集阈值和测试集指标。提交包中的对应目录为：

```text
03_项目代码/artifacts/
├─ resnet1d_weighted/
│  ├─ best_model.pt
│  ├─ normalizer.json
│  ├─ thresholds.json
│  ├─ test_metrics.json
│  └─ misclassified_cases.csv
├─ resnet1d_unweighted/
└─ comparison/
```

下载 PTB-XL v1.0.3 并放到 `data/ptbxl` 后，可以直接使用提交包内的权重复现测试集概率：

```powershell
python -m ptbxl_ecg.predict `
  --data-dir data\ptbxl `
  --split test `
  --checkpoint artifacts\resnet1d_weighted\best_model.pt `
  --output test_predictions.csv
```

## 复现性与限制

- 随机种子默认固定为 42；CUDA 实验仍可能因硬件与底层算子存在细微数值差异。
- 官方 fold 已通过患者隔离检查，不使用随机拆分。
- 模型只处理诊断超类，不等同于临床诊断系统。
- PTB-XL 标签来自结构化心电图报告，可能存在标签噪声；多标签指标不能由单一 Accuracy 代表。
- 合成数据自检结果只证明代码可运行，任何报告或 PPT 必须使用完整 PTB-XL 运行生成的测试集结果。

## 来源

1. Wagner et al. PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data*, 2020. https://doi.org/10.1038/s41597-020-0495-6
2. PhysioNet PTB-XL v1.0.3: https://physionet.org/content/ptb-xl/1.0.3/

本项目仅用于课程教学与研究，不构成医疗诊断工具。

