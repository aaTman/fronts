# Three grid heads on the frozen FrontFinder v2.0.2: results

## Summary

We added three small grid outputs (a thin centerline, a junction map, and symbol-side arrows) to the frozen FrontFinder
v2.0.2 and traced them into front lines. On 729 test analyses from 2019, the heads score a line F1 of 0.28, against 0.14
for the rule step on v2.0.2's own bands (100 km match distance). Symbol side is right for cold fronts (94%) and
stationary fronts (90%), but warm and occluded fronts are poor, and the heads find almost no triple points (1.0%, against 7.0% for the rule step), so
the goal of the card is not met. Open risks: v2.0.2's class probabilities are soft on these inputs, and the
Southern Hemisphere check was not run (section 4).

## Appendix A: Full Draft

### 1. What was tested

| Item | Value |
| --- | --- |
| Backbone | FrontFinder v2.0.2 (Keras 3.14.1 file, UNet3+, 1.78 million parameters), frozen. Run on Keras 3.16 with JAX |
| Heads | Reduce layer, 64-channel trunk, then three heads of two 3x3 layers and one 1x1 layer. They read the last decoder features and the v2.0.2 class probabilities |
| Targets | Centerline (one cell wide), junction map (triple point, other join, free end; 100 km join radius), unit arrows to the symbol side. Built from the analyst's point order |
| Trace | `fronts.grid_trace`: threshold and thin the centerline, cut it at junction peaks, join the pieces at those peaks, one type per piece (top class under it), point order from the arrows |
| Inputs | WeatherBench2 ERA5, 0.25 degrees, CONUS box (128 by 288 cells), 27 channels (section 3). Equivalent potential temperature from `fronts.data.derived` |
| Labels | WPC coded surface bulletins (public), cold, warm, stationary and occluded fronts |
| Data | Train: 1,500 random times from 2011 to 2018, 2020, 2021. Validation: 300 times in 2022. Test: every second time of 2019 (729) |
| Training | 10 epochs of 188 steps, batch 8, AdamW 1e-3, weighted cross entropy and an arrow-angle loss. 7.3 minutes on the Spark GPU, shared |
| Thresholds | Tuned on the validation year by line F1: centerline 0.4, junction 0.85 for the heads (junction 0.85 is the top of the grid). For the rule step, the lowest value tried (0.002) |

The baseline is the rule step in use today (`splines.py` of `frontfinder-app`) on the v2.0.2 class probabilities.

### 2. Scores on the 2019 test year

A drawn point matches within the first distance. A junction matches within the second distance.

| Score | Heads, 100 and 150 km | Rule step, 100 and 150 km | Heads, 50 and 75 km | Rule step, 50 and 75 km |
| --- | --- | --- | --- | --- |
| Line F1 | 0.283 | 0.142 | 0.158 | 0.072 |
| Line recall | 21.3% | 18.8% | 11.7% | 9.8% |
| Line precision | 42.1% | 11.4% | 24.3% | 5.7% |
| Triple points found | 1.0% | 7.0% | 0.0% | 1.9% |
| Drawn junctions that are real | none drawn | 2.1% | none drawn | 0.6% |
| Lines per analysis (analyst: about 22) | 13.9 | 55.5 | 13.9 | 55.5 |

By front type, at 100 and 150 km:

| Type | Right type, heads | Right type, rules | Right side, heads | Right side, rules |
| --- | --- | --- | --- | --- |
| Cold | 86% | 77% | 94% | 76% |
| Warm | 5% | 10% | 62% | 75% |
| Stationary | 31% | 48% | 90% | 63% |
| Occluded | 1% | 4% | 60% | 51% |

Reading the table:

- **Lines.** The heads draw fewer, cleaner lines. Precision is 42% against 11%. Recall is low for both (21% and 19%).
- **Triple points.** Neither method finds them in useful numbers. The heads find 1.0%, and none with the right types. The rule step finds 7.0% but draws 56 lines per analysis, so many junctions are by chance. This was the main goal.
- **Type.** Warm and occluded fronts get the right type about 5% and 1% of the time. v2.0.2 gives these classes a
  maximum probability of 0.16 and 0.27 on the test inputs, so the top class under the line is almost never warm or
  occluded.
- **Side.** The arrows learned the side for cold (94%) and stationary (90%) fronts. For warm and occluded fronts the
  numbers are about 62%, on short matched stretches, and are not reliable.

Earlier run on the small stand-in network (the spline research prototype, 1.5 degrees, not v2.0.2): the heads scored a
line F1 of 0.127 (0.207 with wider thresholds) against 0.615 for the rule step on that network's bands. The two runs
use different grids, inputs and test sets, so they do not compare.

Ceiling of the trace step: on the true targets (analyst centerline, junctions and arrows, prototype grid, 300 test
analyses) the trace gets a line F1 of 0.93 to 0.95, and 27% of triple points. So the trace step is not what limits the
score. The heads are.

### 3. The 27-channel recipe

Read from the rescaling layer of v2.0.2 and tested on 12 real times from the three splits (every channel rescales into 0
to 1): six levels (1000, 925, 850, 700, 500, 300 hPa), and at each level equivalent potential temperature, u wind, v
wind and specific humidity (levels outer, variables inner). Then 10 m u wind, 10 m v wind and geopotential at the
surface. This is an inference. The training config of v2.0.2 was not available.

### 4. Why the scores are low, and what to check

- **v2.0.2 is soft on these inputs.** The largest cold-front probability in 16 test cases was 0.39, and no other class
  passed 0.27. The rule step only draws lines at thresholds of 0.002 to 0.05 (the app uses 0.25 on the sum of the
  classes). Its F1 kept rising as the threshold fell, to the lowest value tried (0.002), so the baseline is not fully tuned.
  Both methods inherit the softness.
- **The inputs may differ from the training inputs.** We used WeatherBench2 ERA5 at 0.25 degrees. v2.0.2 trained on the
  ERA5 icechunk store of the fronts project. The channel check shows the ranges agree. It does not show that the
  values are identical. Scoring the real FrontFinder output on the training store is Stage 0 of the research plan.
- **The labels differ.** v2.0.2 trained on NOAA and TWC analyses with dilated fronts. We scored against WPC bulletins
  (fewer, public, and not the same lines).
- **Small training set.** The heads saw 1,500 analyses and 10 epochs. The validation loss was still falling
  (1.13 to 1.04) and the centerline loss fell slowly.
- **One subsample, one run.** Each number is from one training run and one set of thresholds.
- **Not run: the Southern Hemisphere.** The mirror check needs 0.25 degree southern inputs and TWC labels. The earlier
  spline research tested the mirror rule on the stand-in network (symbol side held at 87% to 99%).

### 5. Maps

Cases are picked by a fixed rule: analyses spread evenly through the test year that have an analyst triple point. They
were not picked by how well a method did.

![Two test analyses over the CONUS box](figures/grid-heads/v202_cases_north.png)

*Figure 1. Left: the analyst. Middle: the rule step on v2.0.2 bands. Right: the grid heads and trace.*

![Four analyst triple points](figures/grid-heads/v202_cases_triple_points.png)

*Figure 2. Four analyst triple points (circles), zoomed in. Same three columns.*

The rule step, at the threshold that scores best, draws long noisy lines along the edges of the box and over the sea.
The heads draw fewer lines and place several main fronts correctly. They break fronts into short pieces and miss
many of them.

### 6. Files

| What | Where |
| --- | --- |
| Heads, trace, targets | `src/fronts/grid_targets.py`, `src/fronts/grid_trace.py`, `src/fronts/grid_heads_v202.py` |
| Pipeline | `scripts/grid_heads/grid_heads_v202.py` (stages `check`, `targets`, `train`, `evaluate`), `fetch_era5_025.py`, `figures_v202.py`, `oracle_trace.py` |
| Configs | `configs/grid_heads_v202_spark.yaml` (Spark), `configs/grid_heads_v202.yaml` (OSCER) |
| OSCER package | `docs/grid-heads-oscer.md`, `scripts/grid_heads/grid_heads_v202.sbatch` |
| Scores and train log | `docs/figures/grid-heads/v202_metrics.json`, `v202_train_log.json` |
| Spark outputs | `~/fronts-spline-head/out/v202_heads/` (weights, drawings, metrics), inputs in `data/v202/` |

### 7. What to try next

1. Score the real v2.0.2 output and the rule step on the fronts training store (OSCER package). If its probabilities
   are sharper there, the soft bands here come from the inputs.
2. Train longer on more analyses (the 1,500 are a subsample of about 9,000), and add a Dice loss to the centerline.
3. Take the type from the heads instead of the v2.0.2 classes: add a type output on the centerline.
4. Run the Southern Hemisphere mirror check once the northern result is sound.
