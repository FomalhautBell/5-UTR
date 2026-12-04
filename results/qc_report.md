# Evo2-7B-262k 5'UTR embedding QC

- rows: 5997 (viral 3715, tobacco 2282)
- layers: ['blocks.24', 'blocks.26', 'blocks.28'] | hidden 4096 | covariance rank 108 (exact: T=108 << d)
- mean pooling: mean.npy [N, 4096] float32
- covariance pooling: cov_basis.npy [N, 4096, 108] float16 + cov_eigval.npy [N, 108] float32; C = (V*lam) @ V.T

## Labels

- RNA/DNA ratio available for 852 rows
- RNA_DNA_label: {'ineligible': 5145, 'middle': 424, 'positive': 214, 'negative': 214}
- RNA_label: {'ineligible': 4688, 'middle': 653, 'positive': 328, 'negative': 328}

## blocks.24

- mean vector L2 norm: median 9.40 (min 7.81, max 11.93)
- covariance trace: median 1.23e+04 | top-1 share 0.944 | top-8 share 0.997
- NaN count: 0

- viral vs tobacco AUC (mean pooling): 0.897
- log10(RNA/DNA) ridge probe, mean pooling: r=0.140 (alpha=10000)
- log10(RNA/DNA) ridge probe, covariance pooling (48-d shared random projection, 1176 features): r=0.129 (alpha=1000)

## blocks.26

- mean vector L2 norm: median 12.75 (min 9.61, max 16.31)
- covariance trace: median 1.24e+04 | top-1 share 0.934 | top-8 share 0.992
- NaN count: 0

- viral vs tobacco AUC (mean pooling): 0.901
- log10(RNA/DNA) ridge probe, mean pooling: r=0.143 (alpha=10000)
- log10(RNA/DNA) ridge probe, covariance pooling (48-d shared random projection, 1176 features): r=0.115 (alpha=1000)

## blocks.28

- mean vector L2 norm: median 13010.41 (min 5629.80, max 17087.76)
- covariance trace: median 2.25e+08 | top-1 share 0.884 | top-8 share 0.983
- NaN count: 0

- viral vs tobacco AUC (mean pooling): 0.891
- log10(RNA/DNA) ridge probe, mean pooling: r=0.179 (alpha=10000)
- log10(RNA/DNA) ridge probe, covariance pooling (48-d shared random projection, 1176 features): r=0.173 (alpha=10000)

## Baseline

- GC content alone vs log10(RNA/DNA): r=0.050

