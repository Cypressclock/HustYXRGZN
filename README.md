# 基于 PTB-XL 的十二导联 ECG 五标签分类

课程作业完整交付仓库：实验报告、汇报 PPT、离线交互演示、PyTorch 源码、训练权重、测试指标与复现说明。

固定标签顺序为 `NORM, MI, STTC, CD, HYP`。

## 直接查看

| 内容 | 入口 |
| --- | --- |
| 离线交互演示 | [docs/index.html](docs/index.html) |
| Word 实验报告 | [01_实验报告.docx](01_实验报告.docx) |
| 汇报 PPT | [02_汇报PPT.pptx](02_汇报PPT.pptx) |
| 完整提交压缩包 | [PTBXL_ECG多标签分类_提交包.zip](PTBXL_ECG多标签分类_提交包.zip) |
| 源码与运行说明 | [03_项目代码/README.md](03_项目代码/README.md) |

仓库启用 GitHub Pages 并选择 `main` 分支 `/docs` 目录后，交互演示的访问地址为：

`https://cypressclock.github.io/Hust-/`

## 交互演示内容

`docs/index.html` 是无需后端、无需联网的单文件页面，内置 11 条真实测试病例：

- 6 条预测完全一致的典型病例；
- 5 条错误预测病例；
- 12 导联原始波形；
- 五类真实标签、预测概率与验证集阈值；
- 正确检出、漏报和误报状态；
- 完整测试集 Macro/Micro 指标、方案对比与标签阳性率。

## 主要结果

主方案使用官方 fold 1–8 训练、fold 9 验证、fold 10 测试。患者交集检查结果均为 0，归一化只拟合训练集，逐标签阈值只在验证集选择。

| 指标 | 主方案 | 对照方案 |
| --- | ---: | ---: |
| Macro AUROC | 0.914 | 0.915 |
| Macro AUPRC | 0.785 | 0.793 |
| Macro F1 | 0.724 | 0.727 |
| Micro AUROC | 0.923 | 0.927 |
| Micro AUPRC | 0.825 | 0.832 |
| Micro F1 | 0.759 | 0.759 |

主方案按验证集 Macro-AUROC 选择权重。未加权、无增强的对照方案在本次测试集上略高，报告、PPT 和网页均保留这一差异，不将加权策略表述为确定提升。

## 代码运行

原始 PTB-XL 数据不提交到仓库。将官方 v1.0.3 的 `records100/`、`ptbxl_database.csv` 和 `scp_statements.csv` 放到 `03_项目代码/data/ptbxl/`，再按项目 README 安装依赖和运行。

无需数据集的快速自检：

```powershell
cd 03_项目代码
$env:PYTHONPATH = "$PWD\src"
python -m unittest discover -s tests -v
python -m ptbxl_ecg.demo --output-dir "$env:TEMP\ptbxl_demo_check"
```

自检使用合成数据，只验证代码可以执行，其中的指标不能作为 PTB-XL 实验结果。

## 数据与声明

- 数据：PTB-XL v1.0.3，21,799 条 100 Hz、12 导联、10 秒记录。
- 标签：使用 `diagnostic=1` 的 SCP 代码映射到五个诊断超类。
- 运行环境：Python 3.13、PyTorch 2.11、CUDA 12.8；模型也可在 CPU 上运行。
- 原始 ECG 数据与训练缓存未上传；网页只内嵌 11 条病例的降采样显示数据。
- 本项目仅用于课程教学与研究，不构成医疗诊断工具。

## 参考

1. Wagner et al. PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data*, 2020. https://doi.org/10.1038/s41597-020-0495-6
2. PhysioNet PTB-XL v1.0.3: https://physionet.org/content/ptb-xl/1.0.3/

