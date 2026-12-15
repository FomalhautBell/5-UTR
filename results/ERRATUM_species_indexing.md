# ERRATUM：物种索引 bug（2026-12-15）

## 结论先说

之前"病毒 RNA 分类 0.92、烟草只有 0.45–0.52（等于瞎猜）"的差距**不是生物学，是脚本 bug**。
修正后：**烟草 cls_rna 0.98–0.99，反而比病毒（0.92–0.94）高**。

## 错在哪

`05_bench.py` 的 `run_cfg`：

```python
df = DF[DF.source == species].reset_index(drop=True)   # 物种子集，局部下标 0..len-1
...
rows = np.where(mask)[0]                                 # 局部下标！
X = load_features(layer, feature, rows)                  # 却拿去索引全表特征数组
```

`embeddings/blocks_*/mean.npy` 和 `features/*_covpca_k64.npy` 都是全量 5997 行的数组
（index.tsv 顺序：viral 0–3714，tobacco 3715–5996）。所以：

- **viral**：物种子集 = 全表前 3715 行，局部 == 全局，恰好没错；
- **tobacco**：局部下标 0..2281 打到的是 **viral 的 0..2281 行特征**——标签是烟草的，特征是病毒的，
  训练出来就是随机水平（AUC 0.45–0.52），cls_ratio 也一样被污染。

## 修正

```python
sp_mask = (DF.source == species).values
df = DF.loc[sp_mask].reset_index(drop=True)
rows = np.where(sp_mask)[0][mask]      # 全局下标
```

这个 fix 其实在 12-04 晚另一份编辑里进了本地 repo（commit,1a038fd），但**服务器上的脚本没同步**，
`bench_results.csv` 也一直是 12-04 17:02 的旧结果，所以结论没被纠正。
2026-12-15 把修好的 05_bench.py 传回服务器，并用 `--pls-k 2` 重跑了 288 个配置（`bench_results_v2.csv`）。

## 修正后的数（max over 6 learners / 5-fold CV）

| 任务 | 物种 | best AUC / r |
|---|---|---|
| cls_rna | viral | 0.940（covpls, layer26） |
| cls_rna | **tobacco** | **0.985–0.989**（covpls/covrp） |
| cls_ratio | viral | 0.640 |
| cls_ratio | tobacco | 0.670 |
| reg_ratio | viral | r 0.20 |
| reg_ratio | tobacco | r 0.28（covpca layer26） |

## 序列相似度不是原因（顺手也排除了）

- labeled 集合的成对 Hamming identity 中位数：viral 0.259、tobacco 0.278；≥0.7 的 pair 都 <0.1%
- 70% 簇：viral 436 条 → 417 簇（最大 10）；tobacco 220 条 → 218 簇（最大 2）
- 1-NN 留一标签一致率：viral 61.9%、tobacco 67.3%（只是略高于 50%，不像"同源族共享标签"）
- 两个库的 90% ANI 分组都是几乎全单例（viral 3654/3715、tobacco 2256/2282）

实验端也没有"病毒更容易"的迹象：检出率 23.4% vs 19.2%、正负 CPM 中位 fold 72x vs 93x、
重复一致性烟草还更高（RNA all-3 rho 0.52 vs 0.33）。所以这个差距从一开始就是假的。
