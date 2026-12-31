# Bounds for the Lieb–Thirring ratios $R_{1,d}$, $d \ge 2$, from projected nonlinear Fourier fields

## Abstract

The paper proves upper bounds for the sharp Lieb–Thirring ratios. For operator-valued potentials and arbitrary magnetic fields, it proves $R_{1,2} \le 1.11436$ and $R_{1,d} \le 1.11224$ for every $d \ge 3$. For scalar potentials it proves $R_{1,3} \le 1.10571$, gives bounds for $4 \le d \le 20$, and proves magnetic-field bounds of 1.10860 in dimension 3 and 1.11148 in dimension 4. Two independently implemented programs verify the certificates used for the operator-valued bounds.

Developed with AI assistance; every certificate is checked in interval or exact rational arithmetic and can be replayed from this archive.

## Results

All bounds above are proved unconditionally. The paper also records conditional values, which its theorems do not use. The scalar-potential values 1.10556 in dimension 3 and the slightly smaller table values for dimensions 4 through 20 are conditional on Abdulsater's Lemma 4.2(b). The further value 1.10540 in dimension 3 is conditional on estimates stated in two preprints.

The full paper is in `paper/article.pdf`; its source and numerical definitions are in `paper/article.tex` and `paper/numbers.tex`.

## Requirements

Use Python 3, NumPy, and SciPy. The checks in this release were run with Python 3.13.5, NumPy 2.4.6, and SciPy 1.17.1.

Run commands from this directory. The paper's primary verifier commands use 12 subdivisions; the second verifier uses 4 subdivisions.

## Certificates

Download `frozen_B5.packed.npz` and `frozen_P3.packed.npz` from the Zenodo record or the corresponding GitHub release assets. Place them in a sibling `certificates/` directory, then run:

```sh
python3 tools/unpack.py
```

This writes `cert/frozen_B5.npz` and `cert/frozen_P3.npz` and prints the array-content hashes below. `cert/frozen_*.npz` is ignored by Git because the packed files are distributed separately.

The d=3 source archive contains 212 arrays; the d=2 archive contains 222. Both packed files preserve every source array read by the verifiers, so none were omitted. The 179 bitwise-symmetric arrays in the d=3 archive and 187 in the d=2 archive are stored by lower triangles. The small `Li` array is stored in full because its transposed entries are not bitwise identical. The hashes cover each array's bytes, dtype, and shape in the scheme used by `tools/pack.py`; they do not depend on the `.npz` container bytes.

| Certificate | Packed size | Array-content SHA-256 |
|---|---:|---|
| `frozen_B5.packed.npz` (d=3) | 190.81 MiB (200,083,418 bytes) | `99df41563e6cb5ea4403d30b2b61cd9519f3e2f2faa64e5ef5d13b3f2b40c0b3` |
| `frozen_P3.packed.npz` (d=2) | 251.18 MiB (263,382,200 bytes) | `249963a850b2c8da398d3c2787b24308c61b6c476166ce44aeb7c951686006e5` |

Both packed files exceed 95 MB and are distributed separately from the code repository.

## Verification commands

| Claim | Command | Expected final output (elapsed-time suffix omitted where printed) | Reference time |
|---|---|---|---:|
| Operator-valued bound, d=3 | `python3 cert/verify_x3.py cert/frozen_B5.npz 12` | `CERTIFIED (d=3): Tbar >= kappa*D with kappa = 0.44954538, R_X <= 1.11223476` | 75 s |
| Operator-valued bound, d=2 | `python3 cert/verify_x3.py cert/frozen_P3.npz 12` | `CERTIFIED (d=2): Tbar >= kappa*D with kappa = 0.44869173, R_X <= 1.11435081` | 90 s |
| Independent check, d=3 | `python3 cert/second/second_verifier.py cert/frozen_B5.npz cert/second/bases.json 4` | `SECOND VERIFIER (d=3): kappa >= 0.44954615, R_X <= 1.11223286` | 10 s |
| Independent check, d=2 | `python3 cert/second/second_verifier.py cert/frozen_P3.npz cert/second/bases.json 4` | `SECOND VERIFIER (d=2): kappa >= 0.44870054, R_X <= 1.11432895` | 35 s |
| Scalar and magnetic bounds | `python3 cert/verify_partb.py 1.11223476` | `CERTIFIED (given R_X): 3: 1.10571, 4: 1.10693, 5: 1.10781, 6: 1.10848, 7: 1.10900, 8: 1.10942, 9: 1.10975, 10: 1.11003, 11: 1.11025, 12: 1.11044, 13: 1.11060, 14: 1.11074, 15: 1.11086, 16: 1.11096, 17: 1.11105, 18: 1.11113, 19: 1.11120, 20: 1.11127` | 20 s |

The numeric arguments 12 and 4 are subdivision counts, not thread counts. The interval controls must fail, which confirms they reject modified input:

```sh
python3 cert/verify_partb.py 1.11223476 badnash
python3 cert/verify_partb.py 1.11223476 badparam
SECOND=1 python3 cert/negative_tests3.py cert/frozen_B5.npz 1.11223286 4 1:2
SECOND=1 python3 cert/negative_tests3.py cert/frozen_P3.npz 1.11432895 4 1:2
```

After unpacking, verify the release files with `shasum -c SHA256SUMS`.

## Conditional checks

The conditional commands read data from [pc2802-lieb-thirring](https://github.com/hamzaab66/pc2802-lieb-thirring), which is not included here. Fetch that repository at commit `140ccf8`, then pass its `data` directory:

```sh
git clone https://github.com/hamzaab66/pc2802-lieb-thirring.git external/pc2802-lieb-thirring
git -C external/pc2802-lieb-thirring checkout 140ccf8
python3 cert/verify_branch2.py external/pc2802-lieb-thirring/data 1.11223476 1/25 72 221/2000 1.10540
python3 cert/verify_highd.py external/pc2802-lieb-thirring/data 1.11223476
```

`verify_highd.py` checks the dimension-dependent values conditional on Lemma 4.2(b). `verify_branch2.py` checks the 1.10540 value conditional on the additional preprint estimates.

| Conditional claim | Command | Expected final output | Reference time |
|---|---|---|---:|
| Lemma 4.2(b) bounds | `python3 cert/verify_highd.py external/pc2802-lieb-thirring/data 1.11223476` | `CERTIFIED (given R_X): 3: 1.10556, 4: 1.10674, 5: 1.10759, 6: 1.10828, 7: 1.10878, 8: 1.10919, 9: 1.10954, 10: 1.10982, 11: 1.11006, 12: 1.11025, 13: 1.11041, 14: 1.11056, 15: 1.11068, 16: 1.11079, 17: 1.11089, 18: 1.11097, 19: 1.11105, 20: 1.11112` | 3 s |
| Additional preprint estimates | `python3 cert/verify_branch2.py external/pc2802-lieb-thirring/data 1.11223476 1/25 72 221/2000 1.10540` | `CERTIFIED (given R_X): R_{1,3} <= 1.1054` | 27 s |

## Citation and license

Cite this release as specified in `CITATION.cff`. All versions are archived under [doi:10.5281/zenodo.25827831](https://doi.org/10.5281/zenodo.25827831), which resolves to the latest version; version 1.0.1 is [doi:10.5281/zenodo.25832440](https://doi.org/10.5281/zenodo.25832440).

The code and included data are licensed under MIT; the paper in `paper/` is licensed under CC BY 4.0. See `LICENSE`.
