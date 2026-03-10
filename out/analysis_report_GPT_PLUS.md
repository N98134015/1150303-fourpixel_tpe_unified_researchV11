# Analysis Report

## Data sources

- **security**: `D:\highway_cuda\1150116_SUM\1150303-fourpixel_tpe_unified_researchV11\out\grid_run\security.csv`
- **security_kind**: `raw`
- **keysens**: `D:\highway_cuda\1150116_SUM\1150303-fourpixel_tpe_unified_researchV11\out\grid_run\keysens.csv`
- **keysens_kind**: `raw`
- **runtime**: `D:\highway_cuda\1150116_SUM\1150303-fourpixel_tpe_unified_researchV11\out\grid_run\runtime.csv`
- **runtime_kind**: `raw`
- **robustness**: `D:\highway_cuda\1150116_SUM\1150303-fourpixel_tpe_unified_researchV11\out\grid_run\robustness.csv`
- **robustness_kind**: `raw`

## Diagnostics

```json
{}
```

## Mode comparisons (3px vs 4px)

### Entropy

- Higher is better: `True`
- Delta mean (4px-3px): `0.035692029460090424`  (CI: [-0.028077204997335205, 0.0997081985450739])
- Delta median (4px-3px): `0.033636769965728064`  (CI: [-0.14819420131352534, 0.2046144443005589])
- Welch t-test p: `0.26842635906054507`  (Holm adj: `0.8052790771816352`)
- Mann–Whitney p: `0.0006038444567442819`
- Cohen's d: `0.16020770731236914`
- Cliff's delta: `0.2866753472222222`

Descriptives:

```json
{
  "3px": {
    "n": 96,
    "mean": 7.633973789857105,
    "median": 7.737080983242544,
    "std": 0.21701540169098546,
    "min": 7.243889836417971,
    "max": 7.865721521173257,
    "iqr": 0.4479449230931847
  },
  "4px": {
    "n": 96,
    "mean": 7.669665819317196,
    "median": 7.770717753208272,
    "std": 0.2284107970374919,
    "min": 7.352703126345606,
    "max": 7.914637308603308,
    "iqr": 0.44942543159153914
  }
}
```

### Corr_H

- Higher is better: `False`
- Delta mean (4px-3px): `0.028273349487374866`  (CI: [-0.05749666102386492, 0.11317611847560376])
- Delta median (4px-3px): `-0.010079907523827036`  (CI: [-0.43436447007846873, 0.412508377097435])
- Welch t-test p: `0.529827616807602`  (Holm adj: `1.0`)
- Mann–Whitney p: `0.17805825333521075`
- Cohen's d: `0.09085014456727859`
- Cliff's delta: `0.11263020833333333`

Descriptives:

```json
{
  "3px": {
    "n": 96,
    "mean": 0.2649858210202817,
    "median": 0.24520590528490688,
    "std": 0.320534092836017,
    "min": -0.2009683548506326,
    "max": 0.6885014107626356,
    "iqr": 0.6264410892180089
  },
  "4px": {
    "n": 96,
    "mean": 0.29325917050765654,
    "median": 0.23512599776107984,
    "std": 0.30159496750339326,
    "min": -0.1121239314371138,
    "max": 0.6762850041341122,
    "iqr": 0.5896350653876876
  }
}
```

### keysens_npcr

- Higher is better: `True`
- Delta mean (4px-3px): `0.03215470348436611`  (CI: [-0.7041292584619941, 0.72869688713037])
- Delta median (4px-3px): `0.004162346537270878`  (CI: [0.0013951740350535147, 0.03242191475159863])
- Welch t-test p: `0.9298388996710171`  (Holm adj: `1.0`)
- Mann–Whitney p: `0.011542669524958582`
- Cohen's d: `0.01272543214471817`
- Cliff's delta: `0.20594618055555555`

Descriptives:

```json
{
  "3px": {
    "n": 96,
    "mean": 98.81091986016152,
    "median": 99.99544106413097,
    "std": 2.5096117707779166,
    "min": 91.602588112602,
    "max": 100.0,
    "iqr": 0.3120056403816136
  },
  "4px": {
    "n": 96,
    "mean": 98.84307456364589,
    "median": 99.99960341066824,
    "std": 2.543884825268447,
    "min": 91.59083731758729,
    "max": 100.0,
    "iqr": 0.10423689602748709
  }
}
```

### encrypt_ms

- Higher is better: `False`
- Delta mean (4px-3px): `858.4938680548178`  (CI: [405.89495254247737, 1312.950673889303])
- Delta median (4px-3px): `583.2934833257848`  (CI: [495.86681250063214, 824.2357220789926])
- Welch t-test p: `0.00041292383568619477`  (Holm adj: `0.001651695342744779`)
- Mann–Whitney p: `4.412867940676299e-06`
- Cohen's d: `0.5193023140940708`
- Cliff's delta: `0.3836805555555556`

Descriptives:

```json
{
  "3px": {
    "n": 96,
    "mean": 1925.7843781249196,
    "median": 1701.9191166715852,
    "std": 1480.6876908407612,
    "min": 372.21853333661176,
    "max": 7578.796233331862,
    "iqr": 1166.8798583232274
  },
  "4px": {
    "n": 96,
    "mean": 2784.2782461797374,
    "median": 2285.21259999737,
    "std": 1809.2792935689763,
    "min": 793.3693666612575,
    "max": 9749.812233329672,
    "iqr": 1300.9568750009448
  }
}
```

## Robustness metrics

### Attack: gaussian

- Table rows: `4`

Comparisons:
- **auc**: delta_mean=-126.35751392160319 (CI=[-128.40217295897742, -124.31285488422895]), p=0.009084818831924567 (Holm=None)
- **slope**: delta_mean=0.2895213720501589 (CI=[0.2764567388696414, 0.30258600523067636]), p=0.028548684515205775 (Holm=None)
- **drop**: delta_mean=-8.291652844822515 (CI=[-8.816219435872858, -7.76708625377217]), p=0.04018654730623377 (Holm=None)

### Attack: saltpepper

- Table rows: `4`

Comparisons:
- **auc**: delta_mean=-0.040952333535479446 (CI=[-0.04865900760252717, -0.03324565946843183]), p=0.07506465470570155 (Holm=None)
- **slope**: delta_mean=34.1339354386636 (CI=[33.131879250668646, 35.13599162665858]), p=0.0005223786283577519 (Holm=None)
- **drop**: delta_mean=-3.4070174292715603 (CI=[-3.65731205459835, -3.1567228039447706]), p=0.017522188695122547 (Holm=None)

### Attack: crop

- Table rows: `4`

Comparisons:
- **auc**: delta_mean=-0.40300752369405535 (CI=[-0.40488302387306696, -0.40113202351504285]), p=0.0008111554701399056 (Holm=None)
- **slope**: delta_mean=44.26045989358481 (CI=[44.087734593330254, 44.43318519383937]), p=0.001966360375656667 (Holm=None)
- **drop**: delta_mean=-10.00592321580085 (CI=[-10.118985811806237, -9.892860619795464]), p=0.002547710350755876 (Holm=None)

### Attack: jpeg

- Table rows: `4`

Comparisons:
- **auc**: delta_mean=-24.778198314161955 (CI=[-36.119378292412875, -13.437018335911034]), p=0.2724011310144408 (Holm=None)
- **slope**: delta_mean=-0.00422531388273481 (CI=[-0.00544050742333713, -0.0030101203421324897]), p=0.175526839846673 (Holm=None)
- **drop**: delta_mean=-0.9408122566650903 (CI=[-1.1471587144337434, -0.7344657988964371]), p=0.13190091686792885 (Holm=None)

## Environment

- Python: `3.11.9`
- numpy: `2.2.6`
- pandas: `3.0.0`
- seaborn: `not installed`
- matplotlib: `3.10.8`
