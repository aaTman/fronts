# Grid heads on FrontFinder v2.0.2, round 2: inputs fixed

## Summary

Round 1 fed v2.0.2 latitude in the wrong order. v2.0.2 reads latitude north first. Our grids run south first. The fix is `grid_heads_v202.north_first`. With it the top cold-front probability rises from 0.36 to 0.81, and the rule step on v2.0.2 bands scores line F1 0.392 on 2019 (was 0.142). The retrained heads score 0.413. The heads still find almost no triple points (1.3%, against 15.0% for the rule step), so the main goal of the card is not met. The rule-step score is below the prototype's 0.62. We found no further input error, and we did not prove why. Open risk: v2.0.2 may have trained on a different label set than the WPC bulletins used here.

## Appendix A: Full Draft

### 1. What was wrong

| Check | Result |
| --- | --- |
| Latitude order | v2.0.2 reads north first (model_1702 does too, and `region_eval` flips for it). The Spark inputs ran south first. Flipping raises the top cold-front probability from 0.36 to 0.81 and the stationary-front value from 0.16 to 0.68. |
| Swap u and v | Worse (0.52 cold-front top value). |
| Swap 10 m u and v | Worse. |
| Flip longitude as well | Worse. |
| Channel recipe, theta-e, units, surface geopotential | Unchanged. All 27 channels rescale into 0 to 1 with the model's own layer. Theta-e comes from `fronts.data.derived`, the code that made the training inputs. |

Rule-step line F1 on 25 validation analyses (100 and 150 km), by probability threshold:

| Threshold | 0.002 | 0.01 | 0.05 | 0.1 | 0.2 | 0.3 |
| --- | --- | --- | --- | --- | --- | --- |
| Before the flip | 0.149 | 0.123 | 0.080 | 0.056 | 0.037 | 0.021 |
| After the flip | 0.146 | 0.268 | 0.387 | 0.378 | 0.335 | 0.270 |

The best threshold moves from the lowest value tried (0.002) to 0.05 to 0.1. That is the sign of sharp bands.

### 2. Training years of v2.0.2

The `schooner_*` configs hold out 2019 as the test year and 2018 as the validation year. Every other year of the 2007 to 2025 store trains. We read this from the configs. We did not confirm that v2.0.2 used these configs, so ask the author. If it did, 2019 is a held-out year.

### 3. Why the score is not 0.62

The prototype trained on the same WeatherBench2 inputs and the same WPC labels as the test. v2.0.2 trained on its own store and labels, and it was never tuned to these bulletins. We did not test this reason. The check is to score v2.0.2 on its own store and labels (the OSCER package in `docs/grid-heads-oscer.md`).

### 4. Scores on the 2019 test year (729 analyses)

Heads retrained for 10 epochs, 3.8 minutes on the Spark GPU. Validation loss 0.844 (round 1: 1.04). Thresholds: centerline 0.4, junction 0.85, rule step 0.1.

| Score | Heads, 100 and 150 km | Rule step, 100 and 150 km | Heads, 50 and 75 km | Rule step, 50 and 75 km |
| --- | --- | --- | --- | --- |
| Line F1 | 0.413 | 0.392 | 0.266 | 0.244 |
| Line recall | 30.9% | 29.5% | 19.6% | 18.3% |
| Line precision | 62.6% | 58.3% | 41.4% | 36.8% |
| Triple points found | 1.3% | 15.0% | 0.2% | 5.9% |
| Drawn junctions that are real | 16.7% | 18.0% | 8.3% | 8.5% |
| Lines drawn per analysis | 7.9 | 15.3 | 7.9 | 15.3 |

| Symbol side right | Cold | Warm | Stationary | Occluded |
| --- | --- | --- | --- | --- |
| Heads | 95.6% | 61.4% | 93.2% | 85.5% |
| Rule step | 95.9% | 96.2% | 84.5% | 86.5% |

| Type right | Cold | Warm | Stationary | Occluded |
| --- | --- | --- | --- | --- |
| Heads | 73.8% | 23.8% | 59.8% | 20.5% |
| Rule step | 74.3% | 43.8% | 74.6% | 48.9% |

Round 1 for comparison (100 and 150 km): heads 0.283, rule step 0.142.

### 5. Southern Hemisphere (mirrored)

The south was mirrored onto the CONUS grid (latitude flipped, northward wind negated) and scored against the TWC global analysis. 76 analyses, every 12 hours from 2024-01-01 to 2024-02-07, ERA5 0.25 degrees from the ARCO store. Thresholds from section 4. Match distances 100 and 150 km.

| Score | North, heads | North, rule step | South, heads | South, rule step |
| --- | --- | --- | --- | --- |
| Line F1 | 0.455 | 0.437 | 0.396 | 0.413 |
| Line recall | 43.1% | 38.9% | 47.8% | 48.1% |
| Line precision | 48.0% | 49.8% | 33.8% | 36.1% |
| Triple points found | 0.0% | 12.7% | 0.0% | 16.1% |
| Side right, cold | 92.7% | 98.5% | 94.6% | 95.1% |
| Side right, warm | 65.9% | 96.7% | 85.8% | 98.0% |
| Side right, occluded | 80.9% | 80.6% | 40.6% | 54.7% |

The south keeps most of the north's line score (heads 0.396 against 0.455). Occluded-front sides are the weak part in the south.

### 6. Maps

`docs/figures/grid-heads/v202_r2_cases_north.png` and `v202_r2_cases_triple_points.png`. Four cases are spread through 2019 and picked by a fixed rule (an analyst triple point inside the area), not by how a method did. Panels: analyst, rule step on v2.0.2 bands, heads with trace. Two of the four cases lie over the Pacific edge of the box, and neither method draws a line there.

### 7. Files

| Item | Where |
| --- | --- |
| Metrics | `docs/figures/grid-heads/v202_r2_metrics.json`, `v202_r2_mirror_metrics.json`, `v202_r2_train_log.json` |
| Spark outputs | `~/fronts-spline-head/out/v202_heads_r2/` |
| Config | `configs/grid_heads_v202_spark_r2.yaml` |
| Code | `scripts/grid_heads/mirror_v202.py` (new), `grid_heads_v202.py`, `north_first` in `src/fronts/grid_heads_v202.py` |
