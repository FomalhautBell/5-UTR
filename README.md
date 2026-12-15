# 5-UTR

用 **Evo2-7B-262k** 的中间层表征预测植物 / 植物病毒 5'UTR 的 RNA 输出效率。
本仓库是目前跑通的「嵌入提取 → 协方差池化 → 简单学习器基准」一条线，数据本身不公开。

## 数据

两套 5'UTR 文库的原始计数（RNA-seq ×3 + DNA-seq ×3），每条 108 nt、纯 ACGT：

| 库 | 行数 | source |
|---|---|---|
| 病毒 | 3715 | `viral` |
| 烟草 | 2282 | `tobacco` |

标签：`RNA_label`（按 RNA 表达量 high/low）、`RNA_DNA_label`（按 RNA/DNA 比值，即"每个 DNA 模板产出多少 RNA"）、
`RNA_DNA_reference = RNA_mean_CPM / DNA_mean_CPM`（连续值，852 行有值）。
列说明见 [data/README.md](data/README.md)，与黄思雨工作汇报（2026-12-03）的逐项核对见
[results/data_provenance.md](results/data_provenance.md)：确认是**6000 小库**（检出数 1,309 vs 汇报 1,311，
DNA 三样本共同检出 423 vs 423），不是 48000 大库。

## 方法

1. **嵌入**：Evo2-7B-262k（`/data/tangchuqi/2604MICRO/Evo2-7B-262k/evo2_7b_262k.pt`），字符级 tokenizer，
   不加 BOS，序列 108 tokens；取 `blocks.24` / `blocks.26` 的残差流（block 输出、final norm 之前）。
2. **池化**（每条序列、每层）：
   - `mean`：`X.mean(0)`，4096 维
   - `cov`：二阶矩 `C = XᵀX/T`（Goodfire 2026 的 covariance-based sequence pooling，不减均值）。
     4096² 太大，存**精确低秩因子** `C = V diag(λ) Vᵀ`（T=108 ⇒ rank ≤ 108，无损），
     总大小 16 GB 而不是 1.2 TB。
3. **协方差特征压缩**（本仓库的基准变量）：
   - `covpca`：P = E[C] 的前 64 个特征向量（无监督，占到 E[C] trace 的 99.8% / 99.3%），特征 = `triu(PᵀCP)`，2080 维
   - `covrp`：P = 固定随机高斯投影（无监督对照），2080 维
   - `covpls`：在 `covpca` 上做 PLS(20)，**每个 fold 内**用训练标签拟合（有监督对照）
4. **验证**：5 折 CV，分组 = 90% 核酸一致性（ANI）连通分量（分类用 StratifiedGroupKFold，回归用 GroupKFold）。

> 注：下面主表里 `covpls` 一列用的是早期「未标准化 + PLS(20)」的写法，已被
> [results/pls_tuning.md](results/pls_tuning.md) 取代：正确做法是**先标准化特征、k 取 2–6**。

## 结果

完整表见 [results/summary.md](results/summary.md)，原始行见 [results/bench_results.csv](results/bench_results.csv)。
指标为 5 折均值 ± 标准差（分类 AUC / 回归 Pearson r）。

> ⚠️ 2026-12-15 勘误：之前的烟草数字受 `05_bench.py` 的**物种索引 bug** 影响（用烟草的标签对上了病毒的特征行），
> 现已修好并重跑（`bench_results_v2.csv`，`--pls-k 2`）。详见
> [results/ERRATUM_species_indexing.md](results/ERRATUM_species_indexing.md)。**"烟草不可预测"是假的**：
> 修正后烟草 cls_rna 0.98–0.99，比病毒还高。病毒数字当时碰巧正确。

### 主结果：`cls_rna`（positive vs negative；viral n=436 / tobacco n=220）

**viral**

| 层 | 特征 | ridge | knn | mlp | lgbm | xgb | rf |
|---|---|---|---|---|---|---|---|
| 24 | mean | 0.858 | 0.672 | 0.777 | 0.783 | 0.795 | 0.751 |
| 24 | covpca | **0.921** | 0.904 | 0.896 | 0.909 | 0.910 | 0.912 |
| 24 | covrp | 0.913 | 0.893 | 0.897 | 0.887 | 0.888 | 0.882 |
| 24 | covpls | 0.913 | 0.875 | 0.913 | 0.904 | 0.906 | 0.911 |
| 26 | mean | 0.814 | 0.632 | 0.718 | 0.726 | 0.734 | 0.719 |
| 26 | covpca | 0.920 | 0.888 | 0.880 | 0.927 | 0.916 | 0.917 |
| 26 | covrp | 0.904 | 0.899 | 0.902 | 0.892 | 0.895 | 0.892 |
| 26 | covpls | 0.940 | 0.903 | 0.928 | 0.911 | 0.924 | 0.925 |

**tobacco**

| 层 | 特征 | ridge | knn | mlp | lgbm | xgb | rf |
|---|---|---|---|---|---|---|---|
| 24 | mean | 0.912 | 0.729 | 0.814 | 0.783 | 0.785 | 0.742 |
| 24 | covpca | 0.976 | 0.972 | 0.912 | 0.980 | 0.975 | 0.980 |
| 24 | covrp | 0.985 | 0.973 | 0.976 | 0.983 | 0.979 | 0.985 |
| 24 | covpls | 0.981 | 0.964 | 0.979 | 0.981 | 0.983 | 0.984 |
| 26 | mean | 0.875 | 0.704 | 0.774 | 0.755 | 0.799 | 0.736 |
| 26 | covpca | 0.980 | 0.921 | 0.898 | 0.976 | 0.975 | 0.978 |
| 26 | covrp | 0.989 | 0.978 | 0.974 | 0.985 | 0.983 | 0.985 |
| 26 | covpls | 0.985 | 0.961 | 0.977 | 0.978 | 0.978 | 0.984 |

要点：

- **协方差池化 > 均值池化**：两个物种都是。viral +0.06–0.11 AUC；tobacco +0.07–0.11（mean 0.70–0.91，cov 0.97–0.99）。
  对学习器也稳定：协方差特征六种 learner 都落在 0.88–0.99。
- **有监督（PLS）只小幅加分，而且必须调维度**：10 seed 重复 CV（viral，layer 26）k=2 是 0.930 ± 0.009，
  不压缩的 covpca 是 0.902 ± 0.010（配对 +0.028，42/50 胜）；k=20 反而比不压缩还差（0.879）。
  见 [results/pls_tuning.md](results/pls_tuning.md)。（该调参当时用的是 viral，viral 索引无误。）
- **随机投影就已经很强**（viral 0.88–0.91；tobacco 0.97–0.99），说明这一层里"二阶结构"本身有信号。
- **RNA/DNA 比值（reg_ratio）还是难**：最好的 r = 0.20（viral）、0.28（tobacco，covpca layer26）。
  比 RNA 表达量分类弱得多，与比值的重复可靠性上限（~0.24）一致（见 data_provenance）。
- **两个物种都可预测，tobacco 甚至更高**；没有"物种差很远"这回事（那是 bug）。

### 其它任务

见 [results/summary.md](results/summary.md)：`cls_ratio`（viral 0.64 / tobacco 0.67）、
`reg_ratio`（r：viral 0.20、tobacco 0.28）。

## 复现

```bash
cd /data/tangchuqi/261204huangsiyu
PY=/data/tangchuqi/miniconda3/envs/Evo2/bin/python

$PY scripts/01_extract_embeddings.py --tsv data/viral_5UTR_counts.tsv data/tobacco_5UTR_counts.tsv \
      --out embeddings --batch-size 8          # ~10 min，峰值显存 ~14 GB
$PY scripts/02_qc_embeddings.py embeddings
$PY scripts/04_features.py embeddings          # E[C] + PCA/随机基 + 90% ANI 分组
$PY scripts/05_bench.py --workers 16 --out bench_results.csv
$PY scripts/06_summarize.py bench_results.csv
```

## 注意

1. **不要用 28 层**：该 checkpoint 后段层有 massive activations（28 层 mean_abs ≈ 195，26 层 0.26），
   协方差 trace 2×10⁸、top-1 特征值占 88%，池化会被少数通道主导。24/26 层是干净的。
   28 层的数组（`cov_basis` 5.1 GB 等）已于 2026-12-04 删除，只保留 QC 里的统计数字；
   `extract_meta.json` 的 `layers` 现在是 `["blocks.24", "blocks.26"]`。
2. 这里的"90% ANI 5 折"实际上接近随机 5 折：5997 条序列在 90% 一致性下切成 5910 个连通分量
   （5839 个是单例，最大簇 5 条）。也就是说不存在同源泄漏；若将来加入同源序列，这个分组才会起作用。
3. bf16 前向在不同 batch 形状下归约顺序不同，重跑单条与批量结果有 1–2% 的相对差异（mean cos 0.986–0.9999）。
4. 没做反向互补平均、没加 BOS。
5. **连续标签的可靠性上限只有 ~0.24**：RNA/DNA 比值的重复间 Spearman 仅 0.135（rep2 vs rep3），
   Spearman-Brown 校正 0.238。基准里最好的回归 r=0.20 已经贴到天花板；要提升得先改进测量（更多重复/更深测序），
   而不是换模型。详见 [results/data_provenance.md](results/data_provenance.md)。

## 环境

`conda env Evo2`（python 3.11 / torch 2.6+cu124 / evo2 0.5.5 / sklearn 1.8 / lightgbm 4.7 / xgboost 3.2），
单卡 RTX 6000 Ada 46 GB。提取脚本支持断点续跑。
