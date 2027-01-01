# ChatGPT 发布后，理工科问答社区发生了什么？

[论文全文](paper/main.pdf) · [汇报幻灯片](slides/main.pdf) · [可编辑 PPTX](slides/presentation.pptx) · [演讲稿](slides/TALK_SCRIPT.md) · [实验结果](experiments/) · [分析代码](src/methods/)

在 Stack Exchange 的计算机科学站（`cs`），月均提问量从 ChatGPT 发布前的 **380.8 条**降至 2026 年前 11 个月的 **28.9 条**。但同一时期，国际象棋站的提问量也下降了 **79.1%**。理工科社区有哪些变化是其他社区也经历的？哪些变化更突出？

本项目用 **2018 年 1 月至 2026 年 11 月**的 Stack Exchange 数据追踪提问量，利用历史帖子分析问题长度，并检验社区活跃度改变后，模型预测的“14 天内得到回答的概率”是否依然准确。

## 主要发现

| 问题 | 研究结果 | 数据依据 |
| --- | --- | --- |
| 提问量是否在 ChatGPT 发布后立即下降得更快？ | 2022 年 12 月至 2024 年 2 月，主分析未发现理工科站点比对照站点下降得更快。2026 年理工科站点降幅更大，但两种检验给出的证据强度不同（野生聚类自助法 p = 0.043，双侧随机化检验 p = 0.081）。 | [早期对比](experiments/exp17b_phase4_expanded_causal_metrics.json) · [长期趋势](experiments/exp10b_full_2026_small_cluster_metrics.json) |
| 留下来的问题有什么变化？ | 在 18 个站点的扩展分析中，变化也出现在较短的问题上。按站点和月份计算，理工科问题长度指标 `ln(1 + 词数)` 的第 25 百分位相对对照组上升了 **0.0976**。仅凭篇幅无法判断问题难度。 | [长度分布](experiments/exp17b_phase4_expanded_causal_metrics.json) · [同主题对比](experiments/exp18_phase4_closure_metrics.json) |
| 怎样让预测概率更接近实际获答率？ | 在 8 个理工科站点的 171,263 条测试问题上，按站点做 Platt 概率校准，将各站等权平均的预期校准误差（ECE，越低越好）从 **9.95%** 降到 **3.15%**。每月用最近 6 个月数据重新训练的误差为 **7.07%**。 | [模型对比](experiments/exp19_g18_construct_validity_and_calibration_metrics.json) |

![左图展示理工科站点与对照站点的季度提问量差异，右图展示 17 个站点各自的月均提问量降幅](figures/fig12_v5_expanded_2026_panel.png)

**如何读图**　左图以 2022 年第三季度为基准，比较两组站点去除季节性后的提问量变化。右图将各站 2026 年 1–11 月的月均提问量与本站 2018 年 1 月至 2022 年 11 月的均值比较。计算机科学站的 **92.4%** 降幅来自右图，不能把它全部归因于 ChatGPT。[查看矢量图](figures/fig12_v5_expanded_2026_panel.pdf)

## 样本与方法

- **14 站主分析**将计算机科学、化学、统计学和物理学 4 个站点与 10 个非编程兴趣站点对比。研究采用双重差分和事件研究，并用随机化检验等方法评估站点数量较少时的统计不确定性。
- **17 站长期跟踪**额外记录学术界、计算机教育和数学教育 3 个站点。这些站点单独展示。研究利用存档与 API 重叠的 14 个月校准两种数据来源，再将提问量序列延长至 2026 年 11 月。[站点分组](configs/sites.json) · [月度缓存](data/processed_v2/se_api_17sites_cache.json)
- **18 站扩展验证**在 14 站基础上加入数学、电子工程、生物学和天文学，覆盖 2018 年 1 月至 2024 年 2 月的 **1,297,032** 条问题。公开记录无法确认提问者的学生身份或个人 AI 使用情况，因此无法直接据此推断学生的学习成效。

## 复核与复现

### 用已有结果核对图中的数字

在仓库根目录打开 PowerShell，运行以下命令即可查看每个站点的基准月均提问量、2026 年校准后的月均提问量和变化百分比。此步骤无需安装依赖或下载原始数据。

```powershell
$results = Get-Content -Raw -Encoding UTF8 experiments/exp10b_full_2026_small_cluster_metrics.json | ConvertFrom-Json
$results.per_site_volume_summary.PSObject.Properties | ForEach-Object {
    [pscustomobject]@{
        Site = $_.Name
        Baseline = $_.Value.pre_q_per_mo
        Monthly2026 = $_.Value.y2026_q_per_mo_cal
        ChangePct = $_.Value.pct_change_2026_vs_pre
    }
} | Sort-Object ChangePct | Format-Table -AutoSize
```

<details>
<summary><strong>从原始存档重新生成上图（Windows PowerShell）</strong></summary>

建议在独立的工作副本中运行。脚本会写入下载记录、处理后的数据、实验结果和图表。项目使用 Python 3.12，17 份原始存档合计约 2.88 GB，解压和处理还需要额外磁盘空间。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install numpy pandas scipy statsmodels scikit-learn matplotlib pyarrow requests py7zr lxml networkx
& $py src/pipeline/download_se_dumps.py
& $py eval/verify_manifest.py verify
```

确认 [SHA-256 清单](MANIFEST.sha256) 中的 23 个文件全部通过校验后，再执行下列命令。解析时将新抽样结果写入 `dist/`，保留仓库中已冻结的标注样本。

```powershell
& $py src/pipeline/parse_se_dumps.py --splits-dir dist/rebuilt_splits
& $py src/methods/exp10b_full_2026_small_cluster_audit.py
& $py src/methods/plot_v5_expanded_2026_panel.py
```

图表输出到 [figures/](figures/)。分析使用已提交的 799 条站点月度计数，无需再次请求 Stack Exchange API。

若校验失败，请先核对 [存档下载记录](data/raw/download_receipt.json) 和文件换行符。冻结版本的 `configs/sites.json` 与 `eval/*.py` 使用 LF，`data/raw/download_receipt.json` 与 `data/splits/ppi_gold_sample_blinded.csv` 使用 CRLF。Git 自动转换换行符也会改变哈希值。

</details>

<details>
<summary><strong>生成匿名复现包</strong></summary>

在仓库根目录运行以下命令，仅需要 Python 标准库。默认输出为 `dist/anonymous_replication_package.zip`，再次执行会替换同名文件。

```powershell
python tools/build_anonymous_replication_package.py
```

压缩包包含实验代码、结果、API 缓存、标注工具和分步说明，不含原始存档。两种打包脚本均可从本机环境变量 `REVIEW_EXCLUDE_TERMS` 读取需要排除的姓名和标识符，每行一项。打包后请另行检查 PDF、文件元数据和双盲评审要求。

</details>

## 更多研究材料

- [论文 LaTeX 源码](paper/main.tex) · [CSCW 稿件](submissions/cscw/main.pdf) · [KDD ADS 稿件](submissions/kdd_ads/main.pdf) · [ICWSM 稿件](submissions/icwsm/main.pdf)
- [匿名稿件打包脚本](tools/build_anonymous_submission_bundle.py) · [复现包生成脚本](tools/build_anonymous_replication_package.py)

## 许可范围

本仓库的 [MIT 许可证](LICENSE) 仅适用于项目原创源代码（包括 `src/` 中的分析与数据处理代码，以及 `tools/` 中的工具代码）。

论文及其 LaTeX 源文件、投稿材料、幻灯片、图表、研究记录、数据集及实验结果不在上述许可范围内。第三方代码与内容（包括 Stack Exchange 帖子及摘录）仍适用各自的许可条款。

The [MIT License](LICENSE) applies only to original source code in this repository. Manuscripts, LaTeX sources, submission materials, slides, figures, research notes, datasets and experimental results are excluded. Third-party code and content, including Stack Exchange excerpts, retain their respective licenses.
