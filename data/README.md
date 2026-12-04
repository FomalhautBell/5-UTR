# 数据说明

原始计数表不随仓库发布（未发表实验数据），服务器路径：

- `data/viral_5UTR_counts.tsv` 3715 行，`source=viral`
- `data/tobacco_5UTR_counts.tsv` 2282 行，`source=tobacco`

列：

| 列 | 含义 |
|---|---|
| Geneid | 5prime_0000 ... 5prime_5999，两张表连续编号 |
| source | viral / tobacco |
| sequence | 108 nt 5'UTR，纯 ACGT |
| RNA_1..3, RNA_sum | RNA-seq 三个生物学重复的原始计数 |
| RNA_1_CPM .. RNA_mean_CPM | 对应 CPM |
| DNA_1..3, DNA_sum | DNA-seq（模板）三个重复的原始计数 |
| DNA_1_CPM .. DNA_mean_CPM | 对应 CPM |
| RNA_DNA_reference | RNA_mean_CPM / DNA_mean_CPM，即"每个 DNA 模板产出多少 RNA" |
| RNA_label | 按 RNA 表达量的 positive / negative / middle / ineligible |
| RNA_DNA_label | 按 RNA/DNA 比值的 positive / negative / middle / ineligible |

合计 5997 行（viral 3715 + tobacco 2282），108 nt，RNA_DNA_reference 有值 852 行。
