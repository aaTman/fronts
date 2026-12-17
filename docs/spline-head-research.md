# A line-drawing head for FrontFinder: feasibility, architecture, and cost

## Summary

This report tests whether a model part on FrontFinder can draw front lines as an analyst does: triple points,
symbol side, and front type. It is feasible, because the labels already store the point order (which fixes the symbol
side) and the shared end points of joined fronts. We recommend one design: add centerline, junction, and symbol-side
grid outputs to the frozen model, and feed them to the current rule step. We do not recommend a line decoder that
writes lines directly, because in the prototype its lines were ragged and scored below the band output with the
current rules. Open risks: the prototype is small, the real FrontFinder output is not yet scored, and the
recommended grid outputs are not built or tested yet.

## Answers to the questions

| Question | Answer | Where |
| --- | --- | --- |
| 1. Is a line head on the current model feasible? | Yes, as grid outputs that feed the rule step. The labels hold what it needs. A head that writes the lines directly (a line decoder) also trained, but its lines were poor, so we do not recommend it | Sections 3, 4, 7 |
| 2. Which architecture? | Three grid outputs on the frozen UNet3+: a thin centerline, a junction map, and symbol-side arrows. The current rule step traces them into lines. If a gap remains, three small follow-ups are listed. The DETR-style line decoder is not recommended | Sections 6, 8 |
| 3. What does it take? | No new labelling. A line-label store and a baseline score of the current product first. Then about 1 to 2 weeks on OSCER for the grid outputs. These times are estimates | Section 12 |
| 4. Can the FrontFinder output improve the head? | Yes, a little in our test. Line F1 rose from 0.344 to 0.365 with a band loss and to 0.379 with bands as input. Triple points found rose from 30% to 34%. One run each | Section 9 |
| 5. Can the model learn the Southern Hemisphere change? | Yes. Mirror the fields and reverse the point order of the lines. Symbol side then stays at 87% to 99% in the south. Without the reversed order it falls to 1% to 13%. Grid outputs carried through the mirror. The line decoder did not | Section 10 |

How the head gets each property right:

| Property | In the labels | In the head |
| --- | --- | --- |
| Triple points | Three fronts share one end point | A junction map. The rule step joins lines there |
| Symbol side | The point order. Symbols are on the left | Symbol-side arrows on the grid, learned from the point order. The temperature and wind rule stays as a check |
| Front type | One type for each line | The top class along the whole line between two junctions, not cell by cell |

Success is measured with one scorer (`fronts.line_scoring`) on the 2019 test year, against the lines in the viewer
today (section 13).

The figures have a page of their own with short explanations: `docs/spline-head-explainer.html`.

## Appendix A: Full Draft

### 1. The question

FrontFinder gives a probability for each front type at each grid cell. The viewer then turns those probabilities
into lines with a rule-based step. The request is a model part (a "head") that sits on the current network and draws
the lines itself, the way an analyst does. Three properties define "the way an analyst does":

- **Triple points.** A cold front, a warm front, and an occluded front meet at one point.
- **Symbol side.** The triangles and half circles point the correct way.
- **Front type.** Each line has one type, and the type changes only where the analyst changes it.

This report answers three questions. Is such a head feasible? Which architecture is best? What does it take?

### 2. How the lines are made today

The lines in the viewer come from `frontfinder/postprocess/splines.py` in the `frontfinder-app` repo. The step has no
learned parts. It does this:

1. Add the cold, warm, stationary, and occluded probabilities. Keep the cells above a threshold (0.25 in the app).
2. Thin each band to a one-cell skeleton. Find the longest path and its branches.
3. Treat skeleton branch points as junctions. Split lines at sharp corners. Pin line ends to junctions.
4. Fit a smoothing spline to each path.
5. Give each stretch the type with the highest probability under it.
6. Pick the symbol side from three clues: the 850 hPa equivalent potential temperature on each side, the wind across
   the line, and the motion since the last time step.

Each property has a weak point in this design:

| Property | Where it comes from today | Weak point |
| --- | --- | --- |
| Triple points | Branch points of the skeleton | A wide or blurred band has no clean branch point |
| Symbol side | A rule on temperature, wind, and motion | The rule is only as good as the line and the type under it |
| Front type | The top class under each cell of the line | The type can flip many times along one line |

### 3. What the labels record

A head can only learn what the labels hold. The current training code reads two things from each analyst line: the
type and the points. It then paints the points onto the grid. We checked what else the files hold.

#### 3.1 Label sources

| Source | Format | Period | Area | What one line stores |
| --- | --- | --- | --- | --- |
| NOAA unified surface analysis | PGEN XML | 2006 to 2025 | Equator to 80N, 130E east to 10E | Type, forming or dissipating stage, ordered points |
| TWC global analysis | GML | 2023-06 onward | Global | Type, ordered points on a smooth curve |
| WPC coded surface bulletin (public) | Text | 2010-09 onward | North America and nearby ocean | Type, ordered points at 0.1 degree |

The first two are the labels FrontFinder trains on. They are on OSCER. The third is a public copy of the WPC part of
the NOAA analysis. We used it for the larger checks because it needs no OSCER access.

#### 3.2 Point order gives the symbol side

The NOAA drawing tool (PGEN) draws front symbols on the left of the point order. The source code says: "By default,
patterns are applied to the left side of the line path." A `flipSide` flag moves them to the right. So the labels can
hold the symbol side in two places: the point order and the flag.

We tested this on one year of WPC bulletins (2019, 2,916 analyses) with ERA5 fields. "Left" means the left side when
you walk from the first point to the last.

| Type | Warmer air on the left | Median contrast (left minus right) | Moved to its left in 3 hours |
| --- | --- | --- | --- |
| Cold | 95.6% of 9,182 | +9.2 K | 95.2% of 14,948 |
| Warm | 8.0% of 4,675 (cold on the left: 92.0%) | -7.9 K | 90.5% of 6,457 |
| Stationary | 90.9% of 9,907 | +7.6 K | 54.6% (it does not move) |
| Occluded | 52.9% of 4,001 | +0.4 K | 82.5% of 5,971 |

The contrast is the 850 hPa equivalent potential temperature 250 km to each side. Cold fronts have warm air on the
left and move left. Warm fronts have cold air on the left and move left. This is the analyst convention: cold-front
triangles point to the warm air, and warm-front half circles point to the cold air. The order is a clean record of
the side.

We then checked samples of the real label files from OSCER.

| Sample | Analyses | Fronts with a `flipSide` flag | Cold fronts that move left | Warm fronts that move left |
| --- | --- | --- | --- | --- |
| NOAA XML, 1 to 2 Jan 2019 | 10 | 0 of 520 | 94.6% of 56 | 95.8% of 24 |
| NOAA XML, 1 to 3 Jan 2025 | 10 | 0 of 991 | 87.8% of 115 | 92.5% of 40 |
| TWC GML, Jan to Feb 2024, Northern Hemisphere | 300 | No such field | 86.3% of 2,861 | 73.0% of 2,196 |
| TWC GML, Jan to Feb 2024, Southern Hemisphere | 300 | No such field | 89.0% of 2,347 | 83.2% of 1,954 |

Three facts follow.

- **No front in the XML samples has a `flipSide` flag.** The point order is the only record of the side, and it is
  enough.
- **The XML order equals the bulletin order.** Of 236 bulletin fronts in the 2019 sample times, 154 have an XML front
  with the same end points. All 154 have the same order. None is reversed. (The other 82 have different end points
  in the two products.)
- **The TWC files follow the same rule in both hemispheres.** A second test shows this more sharply than motion. In
  the north, a cold front that joins another front does so at its first point 93% of the time (warm: 98%). In the
  south it is the last point 91% of the time (warm: 98%). The mirror image is what a left-side rule needs, because
  southern cyclones turn the other way.

#### 3.3 Fronts that meet share an end point

Analysts end one line exactly where the next begins. We grouped line ends within 50 km of each other and counted the
groups.

| Measure | WPC bulletins 2019 | NOAA XML 2019 | NOAA XML 2025 | TWC GML north | TWC GML south |
| --- | --- | --- | --- | --- | --- |
| Fronts per analysis (four types) | 22.5 | 33.2 | 50.3 | 46.8 | 35.2 |
| Troughs per analysis | 18.5 | 18.8 | 48.8 | 30.3 | 12.0 |
| Triple points per analysis | 1.4 | 2.6 | 3.5 | 6.3 | 5.4 |
| Cold meets stationary, per analysis | 4.4 | 6.3 | 9.5 | 7.8 | 5.0 |
| Cold meets warm (no occlusion), per analysis | 1.5 | 1.1 | 4.8 | 5.4 | 5.0 |
| Occluded fronts that end at a triple point | 43% | 43% | 50% | 77% | 86% |
| Front ends that touch another front | 53% to 70% by type | 60% to 68% | 47% to 69% | 48% to 71% | 46% to 64% |
| Ends that stop on the middle of another front | Under 1% | Under 3% | Under 4% | Under 5% | Under 4% |

Three facts follow.

- **Junctions are in the labels.** A triple point is three line ends at one point. A full global TWC analysis holds
  about 12 of them.
- **Most junctions are not triple points.** The most common one is a cold front that becomes a stationary front.
  About half to two thirds of all front ends touch another front. A head that leaves gaps at these joins will look
  wrong even if every triple point is correct.
- **The sources differ in style.** TWC analysts end 77% to 86% of occluded fronts at a triple point. NOAA analysts do
  so about 45% of the time. A head learns the style of its labels.

#### 3.4 Size of the problem

| Measure | WPC bulletins 2019 | NOAA XML samples | TWC GML (global) |
| --- | --- | --- | --- |
| Lines per analysis, mean (maximum) | 41 (77) | 52 to 99 (122) | 124 (under 201) |
| Points per front, median (99th percentile) | 5 (19) | 5 (18 to 26) | 32 (128), already smooth |
| Front length, median (99th percentile) | 710 km (3,100 km) | 1,000 km (4,500 km) | 1,100 km (4,100 km) |

The TWC files store each front as a smooth curve with a multiple of 32 points. They are splines already. In the XML,
6% of fronts carry a forming or dissipating stage, which analysts draw as a broken line.

### 4. Where the current method loses the analyst's structure

We wanted to know how much of the error comes from the rule-based step alone. So we gave it perfect input. We drew
the analyst's fronts as probability bands on the 0.25 degree grid and ran `splines.py` on them. We scored the lines
it drew against the analyst's lines. The test year is 2019 (730 analyses, WPC bulletins).

| Input bands | Line precision | Line recall | Right type (cold, warm, stat., occl.) | Right side (cold, warm, stat., occl.) | Triple points found | Drawn junctions that are real |
| --- | --- | --- | --- | --- | --- | --- |
| 3 cells wide, sharp (the width of the training labels) | 98.4% | 97.1% | 98, 95, 97, 98% | 98, 98, 90, 93% | 80.3% | 79.8% |
| 5 cells wide, blurred by 1.5 cells | 96.2% | 93.8% | 97, 94, 98, 98% | 98, 98, 90, 93% | 45.6% | 51.4% |
| 9 cells wide, blurred by 3 cells | 87.0% | 83.1% | 97, 94, 97, 98% | 98, 97, 89, 92% | 18.6% | 28.5% |

A line point counts as matched within 50 km. A triple point counts as found when three drawn line arms come within
75 km of it. There are 1,021 analyst triple points in the test.

What this shows:

- **The side rule is good.** With the right line and the right type, the rule puts the symbols on the analyst's side
  90% to 98% of the time. Wrong sides in the product come mostly from wrong lines and wrong types upstream.
- **Type survives.** The top class under the line is right 94% to 98% of the time when the bands are right.
- **Junctions do not survive.** With perfect, sharp bands the step finds 80% of triple points. With wider, blurred
  bands it finds 46%, then 19%. It also invents junctions: with the widest bands, 7 of 10 drawn junctions are not
  real.

A cell is 0.25 degree, about 28 km. Real model output is wider and noisier than the sharp case. So the largest loss in
the current design is line
structure: where lines end, where they join, and how many arms meet. That loss is in the step from grid to line. A
better probability map alone does not remove it.

![Rule step on analyst bands of three widths](figures/spline-head/oracle.png)

*Figure 1. The rule step on the analyst's own fronts, drawn as bands of three widths. Symbol side holds. Junctions
are lost as the bands get wider.*

We could not score the real FrontFinder output. The model output is on OSCER, and the public viewer had no line
files for recent cycles. This is the first job of the next stage (section 12).

### 5. Earlier work

#### 5.1 Fronts

Every front paper we found makes a grid map first and then thins it.

| Work | Output | How lines are made | Symbol side | Junctions |
| --- | --- | --- | --- | --- |
| Lagerquist et al. 2019 | Grid of cold and warm fronts | Thinning to a skeleton | None | None |
| Niebler et al. 2022 | Grid of four types | Threshold and connected parts | None | None |
| Justin et al. 2023, 2025 (FrontFinder) | Grid of five types | None in the paper | None | None |
| WindBorne front events | Lines from FrontFinder bands | "Crests of the probability bands" | Motion, temperature contrast, wind | Not described |
| SATFRONT (Dravilas et al. 2026) | Grid of three types | Not described | None | None |

Lagerquist et al. note that their skeleton lines "often have much more complicated shapes than human-analyzed
fronts." We found no paper that writes typed front lines directly from a network, and none on automatic triple
points. This work would be new.

One more number matters. SATFRONT compares the front analyses of five European weather services with each other.
They agree at a critical success index of 0.28 to 0.50 within 150 km. Analysts disagree, so a model cannot match any
one analyst perfectly.

#### 5.2 Line drawing in other fields

Other fields have the same problem: turn a grid of features into a set of typed lines that join correctly.

| Field | Method | Output | How it handles direction | How it handles junctions |
| --- | --- | --- | --- | --- |
| Road maps for driving | HDMapNet | Grid, then thinning and tracing | A direction field | Not handled |
| | MapTR, MapTRv2 | A fixed set of lines, each a list of ordered points | Point order | Shared stretches are repeated in each line |
| | BeMapNet | Curve control points | Point order | Not handled |
| | LaneGAP | A set of directed paths | Point order | Paths are merged into a graph afterward |
| | TopoNet, CGNet | Lines plus a table of which lines connect | Point order | A learned connection table. CGNet predicts junction points |
| Roads from aerial images | Sat2Graph | A grid that stores nodes and their links | Link vectors | Nodes are part of the encoding |
| | RNGDet++ | A walker that steps along the road | Step direction | Branches where several next steps are valid |
| | SAM-Road | Node map, then a link classifier | None | Junction nodes are detected first |
| Building outlines | L-CNN, HAWP | Junction points, then lines between them | None | Junctions come first |
| Sequences | VectorMapNet, Pix2Seq | Points written one at a time | Point order | Not handled |

Two results from that work guide the choice.

- On the nuScenes road-map benchmark, the grid-then-trace method (HDMapNet) scores 23.0 mean average precision. The
  line-set method (MapTR) scores 50.3 with the same camera input, and MapTRv2 scores 61.5. Writing lines directly
  beat thinning a grid by a wide margin there.
- MapTRv2 trains better with extra grid outputs beside the line outputs. The grid outputs are dropped at run time or
  kept as a check.

No method in that field has a true shared point for a junction. They use three workarounds: repeat the shared part
in each line and merge afterward, detect junction nodes and classify the links between them, or store the graph in a
grid.

### 6. Architecture options

| Option | What the head writes | Triple points | Symbol side | Fits the current network | Main risk |
| --- | --- | --- | --- | --- | --- |
| A. Keep the rule-based step | Nothing new | From skeleton branch points. Fragile (section 4) | From the rule. Good when the line is right | Yes, it is in use | The junction loss stays |
| B. Extra grid outputs, then tracing | Centerline, junction map, direction field | Junctions are detected as points | Learned direction field | Yes. Plain convolution layers in Keras | Tracing still has thresholds and can break lines |
| C. Line decoder (not recommended) | A set of lines. Each has a type and ordered points | Line ends meet. Tied by a loss and a snap step | Point order, learned from the labels | Yes. Reads the frozen features | Slow to train. Fixed maximum number of lines |
| D. Point-by-point sequence model | One long list of points | Possible with pointer tokens | Point order | Yes | Slow at run time. Needs the most data |
| E. Node and link graph | Junction and end nodes, then typed links | Junctions are first-class | Needs a direction class per link | Yes | Long curved fronts need many middle nodes |
| F. Diffusion over line sets | Samples of whole analyses | Learned | Learned | Yes | Costly. No clear single answer to show |

**Recommendation: option B. Option C, the line decoder, is not recommended.**

Before the prototype we expected to recommend option C. The tests changed that.

- **The rule step fails at one place.** It keeps type and side when the line is right. It loses junctions when the
  bands are wide (section 4). A thin centerline and a junction map remove the cause of that loss.
- **The grid route drew better lines in the prototype.** Band output plus rules had a line F1 of 0.62. The line
  decoder had 0.42 (section 7).
- **The decoder's maps look poor.** Its lines are short, ragged, and doubled, and they do not meet at junctions
  (Figures 4 and 5). It draws 38.5 lines where the analyst draws 22.9.
- **The grid route carried through the mirror.** The line decoder did not (section 10).
- **Option B is cheap.** It is plain convolution layers on the frozen UNet3+. The current product does not change.
- Options D, E, and F cost more than option B. Option E returns in section 8.2 in a smaller form, as a follow-up on
  top of the grid outputs.

One result from the decoder is still useful. It learned the symbol side from point order alone (87% to 95%). So the
labels can teach the side, and the symbol-side grid output of option B uses the same signal.

### 7. Prototype

We built a small network to compare the two ways to get lines. It tests the idea. It is not the final design.

![The prototype network](figures/spline-head/architecture.png)

*Figure 2. The prototype network. One backbone feeds two paths. The upper path gives probability bands, and the
current rule step turns them into lines. The lower path is the line decoder. Dashed boxes are used in training only.*

#### 7.1 Setup

| Item | Value |
| --- | --- |
| Input | 16 fields from ERA5 at 1.5 degree (WeatherBench2): temperature, humidity, wind, and equivalent potential temperature at 850 and 925 hPa, four surface fields, and the sine of latitude |
| Area | Latitude 15N to 82.5N, longitude 172.5E to 337.5E. 46 by 111 cells |
| Labels | WPC coded surface bulletins. Four types: cold, warm, stationary, occluded |
| Years | Train: 2011 to 2018, 2020, 2021 (about 14,500 analyses). Validation: 2022. Test: 2019 (1,458 analyses) |
| Network | 4.69 million parameters, PyTorch |
| Band head | Four probability maps on a 0.75 degree grid. The target is the analyst's lines painted 3 cells wide |
| Line decoder | 64 queries and 4 layers. A query is one slot that can hold one front. Each query gives a type (or "no front") and 12 ordered points |
| Line loss | One-to-one matching (the Hungarian method) pairs each analyst front with one query. Points are compared in the analyst's order, so a front written backwards counts as wrong |
| Training | 45 epochs, 107 minutes on one GPU of the Spark |
| Thresholds | Picked on the validation year by line F1: 0.5 for the decoder, 0.7 for the rule step |

We scored three methods on the same test analyses:

- **Line decoder.** The decoder's lines as written. Symbols go on the left of the point order. No physical rule is
  used. Line ends that lie close together are snapped to one point before scoring.
- **Band head + rules.** The band maps go through the app's rule step (`splines.py`). This is the current method at
  small scale.
- **Analyst bands + rules.** The analyst's own lines, painted as bands on the same grid, go through the rule step.
  This is the upper reference for the rule step at this grid size.

#### 7.2 Scores

A drawn line matches when it is within 100 km of an analyst line. A junction matches within 150 km. The distances
are wide because one grid cell is about 80 km.

| Score | Line decoder | Band head + rules | Analyst bands + rules |
| --- | --- | --- | --- |
| Line precision | 37.6% | 65.6% | 98.6% |
| Line recall | 47.5% | 57.9% | 97.6% |
| Line F1 | 0.420 | 0.615 | 0.981 |
| Right type (cold, warm, stat., occl.) | 62.6, 49.0, 60.1, 62.7% | 79.2, 47.3, 73.3, 77.6% | 99.1, 88.1, 92.0, 91.0% |
| Right side (cold, warm, stat., occl.) | 95.4, 88.5, 92.9, 86.6% | 98.1, 98.1, 88.2, 93.0% | 96.9, 97.3, 88.7, 91.7% |
| Triple points found | 39.5% | 20.2% | 62.1% |
| Triple points found with the right types | 27.9% | 13.1% | 55.7% |
| Drawn junctions that are real | 11.9% | 28.3% | 47.9% |
| Lines per analysis (analyst: 22.9) | 38.5 | 20.9 | 21.9 |
| Three-arm junctions per analysis (analyst: 2.34) | 6.1 | 3.1 | 3.7 |

![Prototype scores](figures/spline-head/prototype_scores.png)

*Figure 3. Prototype scores on the 2019 test year. Blue is the line decoder, orange is band head + rules, green is
the upper reference.*

The same test with tighter distances (50 km for lines, 75 km for junctions):

| Score | Line decoder | Band head + rules | Analyst bands + rules |
| --- | --- | --- | --- |
| Line F1 | 0.227 | 0.376 | 0.902 |
| Triple points found | 15.5% | 6.4% | 23.6% |
| Drawn junctions that are real | 4.4% | 12.7% | 33.2% |

The order of the methods does not change. All numbers fall, because 50 km is less than one grid cell here.

#### 7.3 What the drawings look like

The cases below were picked by a fixed rule: analyses spread evenly through the test year that have an analyst
triple point inside the area. They were not picked by how well a method did.

![Two test analyses over the full area](figures/spline-head/cases_north.png)

*Figure 4. Two test analyses over the full area. Left: the analyst. Middle: band head + rules. Right: the line
decoder. Thin lines over the sea are sea level pressure. Land is beige.*

![Four analyst triple points](figures/spline-head/cases_triple_points.png)

*Figure 5. Four analyst triple points (black circles), zoomed in. Same three columns.*

- **Band head + rules** draws smooth lines in the right places, with the right symbols on the main fronts. At a
  triple point it often draws one line through the junction: the occluded front runs into the cold front, and the
  warm front is missing or has the wrong type.
- **The line decoder** puts pieces of all three fronts near the junction, with symbols on the correct side. But the
  pieces are short and ragged. They do not meet. Several queries draw the same front.

#### 7.4 What the prototype shows

1. **Point order teaches the symbol side.** The decoder puts symbols on the analyst's side 87% to 95% of the time.
   It has no temperature or wind rule. It learned this from the order of the analyst's points alone.
2. **The grid route draws better lines at this scale.** Line F1 is 0.615 against 0.420. Type agreement is higher for
   three of the four types.
3. **The decoder finds more triple points, and invents many more.** It finds 40% against 20%. But only 1 in 8 of
   the junctions it draws is real, against 2 in 7 for the grid route.
4. **The decoder overfits and overdraws.** Its validation loss was lowest at epoch 13 (0.51) and rose to 1.18 by
   the last epoch, while the training loss fell to 0.26. It draws 38.5 lines where the analyst draws 22.9.
5. **Junctions need a fine grid or a direct output.** With perfect bands the rule step finds 62% of triple points on
   this 0.75 degree grid, and 80% on the 0.25 degree grid (section 4).

Limits: the network and the grid are small, the decoder is a plain design with none of the training aids of the
published methods, and each number is from one training run.

### 8. Recommended design

![The recommended design](figures/spline-head/recommended.png)

*Figure 6. The recommended design. Grey parts exist today and are not retrained. Blue parts are new. The dashed row
is optional.*

| Part | Design | Reason |
| --- | --- | --- |
| Input to the head | The last decoder features of the frozen UNet3+ and its class probabilities | The head adds to the current model. The current product does not change |
| Centerline output | One map, one cell wide, of where the analyst's line is | The rule step no longer thins a wide band. That thinning is where junctions are lost (section 4) |
| Junction output | A map with three classes: triple point, other join, free end | Junctions are found as points. They do not depend on the shape of a skeleton |
| Symbol-side output | A unit vector at each centerline cell that points where the symbols point | Learned from the analyst's point order. It turns like the wind under the mirror (section 10) |
| Rule step | Trace the centerline. Join lines at the junction map. Give each line between two junctions one type. Take the side from the vector, with the current temperature and wind rule as a check | A small change to code that is in use. It can be scored against the current product at once |
| Training | Small convolution heads on the frozen features. Targets come from the line-label store | Cheap. No new labelling |

#### 8.1 Not recommended: the DETR-style line decoder

The prototype tested a decoder that writes each front as a type and a list of ordered points (section 7). We do not
recommend it.

| Evidence | Line decoder | Band head + rules |
| --- | --- | --- |
| Line F1, 2019 test year | 0.420 | 0.615 |
| Line precision | 37.6% | 65.6% |
| Right type: cold, warm, stationary, occluded | 63, 49, 60, 63% | 79, 47, 73, 78% |
| Lines for each analysis (analyst: 22.9) | 38.5 | 20.9 |
| Drawn junctions that are real | 11.9% | 28.3% |
| Line F1 on mirrored southern fields, as a share of the northern value | 37% | 64% |
| How the maps look (Figures 4, 5, 10) | Short, ragged, doubled pieces that do not meet | Smooth lines in the right places |

Published line-set methods got much better with extra parts: queries that start on the image features, feature
sampling at the points, and training aids (MapTR to MapTRv2). Those parts could help here too. But they are weeks of
work with no evidence yet that they beat the grid route, so the decoder is not in the plan.

#### 8.2 If the grid outputs leave a gap: other ways from grid to lines

These are options, not a plan. Each one starts from the grid outputs and the rule lines. None of them was tested.

| Way | How | For | Against | Rough cost |
| --- | --- | --- | --- | --- |
| A. Snake refinement | Start from the rule lines. Move their points onto the ridge of the centerline map, with a term that keeps the line smooth. Pull line ends to the peaks of the junction map | No training. Lines stay smooth. Easy to test | It cannot add a missed front or change a type. It has weights to tune | Days to one week |
| B. Junction and type fixer | A small model looks at each rule line and each junction with the features around it. It decides: joined or not, the type of each arm, one type for the line | It aims at the measured losses (junctions and type). It keeps the smooth rule lines. It is small | It cannot add a missed front. It needs training samples cut from rule lines | One to two weeks |
| C. Learned graph on the skeleton | The network marks nodes (junctions, ends, points along the line) and says which nearby nodes are linked, as in Sat2Graph and SAM-Road. Lines are read from the graph | Junctions are part of the output. It is all convolutions, so it carries through the mirror. No fixed number of lines | Long curved fronts need many nodes. The link step has thresholds. New code to read the graph | Three to four weeks |

Our order would be A, then B, then C. A and B are small and keep the lines that already look right.

Troughs, drylines, and the other line types go in as extra classes. They have no side, so their order is free in the
matching. The forming and dissipating stages can be a second small class output per line.

### 9. Using the FrontFinder output in the head

Taylor asked: can the FrontFinder output improve the line head? Yes. There are four ways to use it. They can be
combined.

| Way | How | What it gives | Cost |
| --- | --- | --- | --- |
| 1. Frozen backbone | The head reads the last feature map of the frozen UNet3+ | All that FrontFinder knows about where fronts are and what type they are. The current product does not change | None. This is the base design in section 8 |
| 2. Input and starting points | Feed the 9 class probabilities to the decoder with the features. Start each line query on a ridge of the probability map, and start junctions on its branch points | The decoder starts close to the answer, so it trains faster and misses fewer fronts | A few lines of code |
| 3. Training signal | Train the band output and the line output together. Or: draw the predicted lines softly on the grid and make them agree with the FrontFinder bands | The second form needs no analyst lines. It can train the head where no line labels exist, for example in the Southern Hemisphere before 2023 | A differentiable line-drawing step for the second form |
| 4. Check at run time | Read the band probability under each decoded line | A second confidence value for each line. Lines with no band under them are dropped or flagged | None |

One caution applies to ways 1 and 2. FrontFinder bands are sharper in the years it trained on than in new years. A
head trained on those years sees input that is better than it will see later. Train the head on years FrontFinder
did not train on, or make the bands for the training years with a FrontFinder copy that did not see them.

#### 9.1 Test in the prototype

We trained the line decoder three ways, for 9 epochs each. All three were scored the same way on the 2019 test
year (line match 100 km, junction 150 km).

- **Fields only.** No band information. The band loss is off.
- **Fields + band loss.** The band head trains together with the decoder (way 3).
- **Fields + bands as input.** Four predicted band maps go in as extra input fields (way 2). The maps come from the
  full prototype of section 7. They stand in for FrontFinder output, which is on OSCER.

| Score | Fields only | Fields + band loss | Fields + bands as input |
| --- | --- | --- | --- |
| Line F1 | 0.344 | 0.365 | 0.379 |
| Line precision | 30.3% | 32.0% | 33.9% |
| Line recall | 39.8% | 42.6% | 43.1% |
| Right type (cold, warm, stat., occl.) | 55.6, 46.2, 59.0, 59.2% | 59.8, 46.9, 59.5, 54.4% | 60.7, 49.7, 58.0, 60.3% |
| Right side (cold, warm, stat., occl.) | 90.6, 81.6, 86.8, 76.6% | 89.9, 85.5, 88.2, 77.8% | 90.5, 82.4, 85.7, 79.3% |
| Triple points found | 29.7% | 34.2% | 34.3% |
| Drawn junctions that are real | 12.7% | 11.6% | 11.7% |

![Band-input test](figures/spline-head/band_input.png)

*Figure 7. The line decoder trained three ways. Band information gives a small gain in lines and in triple points
found.*

What this shows:

- Both uses of band information help a little, in the same direction. Line F1 rises by 0.02 and by 0.035. Triple
  points found rise by about 4 points.
- The share of drawn junctions that are real does not change. Band information does not fix invented junctions.
- Each arm ran once. Gaps this small are not firm. Repeat with three random seeds before a decision depends on them.
- The band maps for the input arm came from a model that trained on the same years. This is the caution above. The
  test year was not in training for any arm.

The larger effect is in section 7. With the rule step, band output alone gave better lines than the decoder. So the
strongest use of the FrontFinder output is as the base: the grid outputs are built on its features.

### 10. The Southern Hemisphere

Taylor asked: southern fronts are mirrored, and the northward wind changes sign. Today FrontFinder runs on a
vertically flipped dataset to draw them. Can the model learn this change?

#### 10.1 What the mirror does to a line

Mirror a southern weather state at the equator: flip the latitudes and negate the northward wind. The result obeys
the same physics as a northern state, so a network trained in the north can read it. This is why the flipped
dataset works for the probability bands.

Lines need one more step. A mirror swaps left and right. The symbols of a mirrored front are on the right of its
point order. Reverse the point order, and they are on the left again. So the rule for labels is: **mirror the
latitudes and reverse the point order**. The front type does not change. Junctions do not change.

The TWC labels follow this rule already (section 3.2). A northern cold front starts at its junction 93% of the time.
A southern cold front ends at its junction 91% of the time.

| Item | Change under the mirror |
| --- | --- |
| Latitude | Sign flips |
| Northward wind (all levels and 10 m) | Sign flips |
| Other odd fields, if used: vorticity, north-south gradients, Coriolis parameter | Sign flips |
| Temperature, humidity, pressure, eastward wind | No change |
| Line points | Latitude sign flips, and the point order is reversed |
| A grid target for the symbol side | Store it as a vector that points where the symbols point. It then flips like the wind |
| Front type, junctions | No change |

#### 10.2 Three ways to put it in the model

| Way | How | Needs southern labels | Fits the frozen UNet3+ | Weak point |
| --- | --- | --- | --- | --- |
| A. Mirror in the pipeline, with a hemisphere flag | Each hemisphere goes through the model in the northern form. The southern half is mirrored on the way in, and its lines are mirrored back with reversed order. One extra input channel says which hemisphere it is | No. They improve it | Yes. The UNet3+ sees what it sees today | Two passes. Lines near the equator need an overlap zone |
| B. One global pass with mirror training | The model sees the globe as it is, with signed latitude as an input. Half of the training samples are mirrored (fields and labels) | No. They improve it | No. The UNet3+ was trained in the north only, so it must be retrained with the same mirror step | Symmetry is learned, not exact |
| C. Mirror-symmetric layers | Tie the weights so that the network gives mirrored output for mirrored input by design | No | No. It needs a new network | It cannot learn real differences between the hemispheres |

**Recommendation: way A now, way B when the UNet3+ is next retrained.**

- Way A makes the mirror part of the model's data path in training and at run time. The only new piece is the
  reversed point order. It works with the frozen UNet3+ and needs no southern labels to start.
- The hemisphere flag lets the head learn real differences: more ocean, Antarctica, and the style of the southern
  analyses. The TWC southern lines (2023-06 onward), mirrored to the northern form, train it. Northern and southern
  samples share all weights, so the short southern record borrows from 20 years of northern labels.
- Way B gives one pass and no seam. It is the right form once the backbone is trained on the globe. The mirror step
  (flip the rows, negate the northward wind, reverse the point order) then doubles the training data in both
  directions.
- Way C costs the most and removes the freedom to differ. We do not recommend it.

#### 10.3 How to test it

| Test | What it shows | Needs |
| --- | --- | --- |
| Mirror round trip | Lines of a mirrored input, mirrored back, equal the lines of the input. Exact for way A. For way B it measures how well the symmetry was learned | No labels |
| Southern scores | Line, type, side, and junction scores against TWC southern lines, next to the northern scores from the same model and period. The gap is the cost of the hemisphere | TWC lines, held-out months |
| Order control | Score the southern lines again without the order reversal. Side agreement must fall to near zero. This proves that the side score can see the error | TWC lines |
| Physics check | Cold-front symbols point to the warmer air, and fronts move toward their symbols, in each hemisphere | No labels. Works for years before 2023 |
| Seam check | Count lines that end or repeat within 10 degrees of the equator | No labels |

#### 10.4 Test: the northern network on mirrored southern fields

The prototype saw northern data only. We gave it southern fields in the northern form: latitudes flipped and the
northward wind negated. We mirrored its lines back with reversed point order. We scored them against TWC analyst
lines. For comparison we scored the same network in the north, against TWC lines of the same times.

| Item | Value |
| --- | --- |
| Times | 76 analyses, every 12 hours, 1 January to 7 February 2024 |
| Fields | ERA5 from the public ARCO store, regridded to 1.5 degree. Checked against WeatherBench2: 850 hPa temperature differs by 0.013 K (rms) |
| Southern area | The mirror of the northern area: latitude 15S to 82.5S, same longitudes |
| Rule step | Ran without its motion clue, because the analyses are 12 hours apart |
| Distances | Line match 100 km, junction 150 km |

| Score | Decoder, north | Decoder, south mirrored | Band head + rules, north | Band head + rules, south mirrored |
| --- | --- | --- | --- | --- |
| Line precision | 28.2% | 8.3% | 46.5% | 28.9% |
| Line recall | 22.0% | 10.4% | 25.5% | 16.4% |
| Line F1 | 0.247 | 0.092 | 0.330 | 0.209 |
| Right type (cold, warm, stat., occl.) | 69.8, 47.1, 52.1, 56.5% | 35.5, 22.6, 36.6, 32.3% | 82.7, 30.1, 67.1, 72.4% | 73.6, 52.0, 47.2, 90.9% |
| Right side (cold, warm, stat., occl.) | 96.3, 81.3, 92.5, 81.0% | 89.8, 83.6, 91.1, 74.0% | 98.4, 98.3, 90.8, 91.7% | 97.9, 98.6, 87.3, 90.8% |
| Right side without the reversed order | | 10.2, 16.4, 8.9, 26.0% | | 2.1, 1.4, 12.7, 9.2% |
| Triple points found | 21.0% | 5.4% | 7.3% | 5.4% |
| Drawn junctions that are real | 11.3% | 1.7% | 22.1% | 16.5% |
| Lines per analysis (analyst: 27.8 north, 18.7 south) | 38.6 | 35.2 | 20.7 | 17.6 |

![Mirror check, band head + rules](figures/spline-head/mirror_bands_plus_rules.png)

*Figure 8. Band head + rules, north against mirrored south. Green is the control without the reversed point order.*

![Mirror check, line decoder](figures/spline-head/mirror_line_decoder.png)

*Figure 9. The line decoder, north against mirrored south. Same layout.*

![Two southern analyses](figures/spline-head/cases_south.png)

*Figure 10. Two southern analyses, drawn in true southern latitudes after the lines were mirrored back. Left: the
TWC analyst. Middle: band head + rules. Right: the line decoder.*

What this shows:

1. **The mirror rule is right.** With the reversed order, band head + rules puts symbols on the analyst's side 87%
   to 99% of the time in the south. That is the same as in the north. Without the reversed order the share falls to
   1% to 13%. The control proves that the score can see the error.
2. **The grid route carries through the mirror.** Its line F1 in the south is 64% of its northern value (0.209
   against 0.330). No southern data was used in training.
3. **The line decoder does not carry through.** Its line F1 in the south is 37% of its northern value (0.092 against
   0.247). Type agreement falls for every type (cold fronts: 70% to 36%). It draws 35 lines where the analyst draws 19.
4. **Both northern scores are lower than in section 7.** The network trained on WPC lines, and TWC analysts draw in
   a different style. This gap is the style risk in section 14.

We did not test why the decoder fails in the south. The likely cause is that each query learns a fixed starting
place, and southern fronts are in other places. The check is to start the queries on the band map, or to train with
shifted crops, and to run this test again.

What this means for the design:

- Use grid outputs. They are safe under the mirror.
- This is one more reason not to build the line decoder.
- The sample is small: 76 analyses of one season. Repeat on a full year in stage 0.

### 11. How the head gets each property right

| Property | In the labels | In the head | How we check it |
| --- | --- | --- | --- |
| Triple points | Three line ends at one point | A joined flag per end, a junction map, a loss that ties the ends, a snap step | Share of analyst triple points with three drawn arms. Share of drawn junctions that are real |
| Other joins | Two line ends at one point | The same parts | Share of analyst joins that are joined in the drawing |
| Symbol side | The point order | A symbol-side vector on the grid, trained from the analyst's point order. Symbols go where it points | Share of line length with symbols on the analyst's side, by type |
| Front type | One type per line | One class output per line | Share of matched line length with the analyst's type, by type |

### 12. What it takes

#### 12.1 Stages

| Stage | Work | Where | Size |
| --- | --- | --- | --- |
| 0. Baseline and labels | Build a line-label store from the XML and GML (type, stage, ordered points, joins). Score the current product (UNet3+ plus `splines.py`) on the 2019 test year with `fronts.line_scoring` | OSCER | Days. CPU only, plus one inference pass |
| 1. Grid outputs | Add the three grid heads to the frozen UNet3+ and train them. Feed the junction map and direction field to the current rule-based step. Score it | OSCER, existing Keras training | About one to two weeks |
| 2. Follow-up, only if stage 1 leaves a gap | One of the three ways in section 8.2. Score it against stages 0 and 1 | OSCER | Days to four weeks, by the way chosen |
| 3. Global and viewer | Fine-tune on the TWC global lines. Add the lines to the viewer. Check that lines do not jump between time steps | OSCER, then the app host | About two weeks |

Each stage ends with a score on the same test year, so each can stop the project or change the plan. The times are
estimates.

Start stage 2 only when stage 1 does not reach the pass marks in section 13. If stage 1 reaches them, stage 2 is
not needed.

#### 12.2 Data and labels

- **Labels.** No new labelling. The line-label store is new code that keeps what the current reader drops: point
  order, joins, and stage. `fronts.data.pgen` (XML) and `fronts.data.gml` (GML) already read the points in order. The
  store is small (megabytes per year).
- **NOAA lines.** 2006 to 2025 at 3 hours is about 58,000 analyses, each with 30 to 50 fronts and 2 to 4 triple
  points.
- **TWC global lines.** 2023-06 onward at 3 hours is 7,000 to 10,000 analyses (the count depends on where the
  archive ends). Each has about 80 fronts and 12 triple points. Many fronts do not change between 3-hourly files, so
  the number of independent samples is lower.
- **Inputs.** The ERA5 store on OSCER, as today. The UNet3+ runs frozen during head training, or its features are
  written once to a zarr store.

#### 12.3 Compute

The prototype has 4.7 million parameters. It trained in under two hours on one GPU of the Spark, at 1.5 degree
input, on about 14,500 analyses. The grid outputs are small convolution heads on frozen features, at 0.25 degree on
the 320 by 960 grid. Our estimate is under one day for each training run on one OSCER GPU, and a few runs to tune
it. This is an estimate from the prototype. It is not a measurement.

#### 12.4 Code

- The current model is Keras. The grid heads (stage 1) are plain Keras layers.
- The rule step is Python in the `frontfinder-app` repo. Its changes are small: trace a centerline, read a junction
  map, read a side vector.
- The prototype is PyTorch. It is research code and does not ship.

### 13. How to measure success

Score the head against the current product on the same test year (2019, the repo's test year), with the same
analyst lines. `fronts.line_scoring` gives every number below. It has unit tests.

| Score | Meaning | Reference today |
| --- | --- | --- |
| Line recall and precision at 50 and 100 km | Analyst line found. Drawn line is real | Measure in stage 0 |
| Type agreement, by type | Matched line length with the analyst's type | Measure in stage 0 |
| Side agreement, by type | Symbols on the analyst's side | Measure in stage 0. Upper reference of the rule with perfect lines: 90% to 98% |
| Triple points found | Three drawn arms at an analyst triple point | Measure in stage 0. Upper reference of the rule with perfect sharp bands: 80% |
| Drawn junctions that are real | A check that the head does not invent junctions | Upper reference of the rule: 80% |
| Joins found (to add) | Two drawn ends meet where the analyst joined two fronts | Not in the scorer yet |
| Lines per analysis | The head draws about as many lines as the analyst | 22.5 fronts per WPC analysis |

Proposed pass marks for the head against the stage 0 baseline:

- Line recall and precision: not lower by more than one point.
- Type and side agreement: not lower for any type.
- Triple points found: higher by 20 points or more, with the share of real drawn junctions not lower.

Two more checks:

- **Analyst against analyst.** Where two label sets cover the same area and time, score one against the other with
  the same scorer. That gives the level at which analysts agree, which is the real ceiling.
- **Eyes.** Draw the analyst, the current product, and the head side by side for 50 random test times. A
  meteorologist says which one they would publish.

### 14. Risks and open questions

| Risk | Why it matters | What to do |
| --- | --- | --- |
| The prototype is small | 1.5 degree input, a small network, the WPC area, public bulletins | Stage 0 and stage 1 test the idea on the real model and labels before the decoder is built |
| The grid outputs are not tested | The prototype tested the band output and a line decoder. It did not test a centerline, junction, or symbol-side output | Stage 1 is short, and it is scored against the current product before anything else is built |
| The line decoder is set aside on a small test | A plain decoder at 1.5 degree lost. A larger one with the published training aids could do better | Keep the scorer and the prototype code. Return to it only if the grid route stalls |
| Each test ran once | Small gaps, such as the band-input gain, can be chance | Repeat with three random seeds before a decision depends on a small gap |
| Analysts disagree | Services agree at 0.28 to 0.50 (SATFRONT). NOAA and TWC draw occlusions differently | Choose the style to follow. Report analyst-against-analyst scores |
| Global labels are short | TWC lines start in 2023-06. Southern Hemisphere labels exist only there | Pre-train on NOAA lines, fine-tune on TWC lines. Hold out whole months |
| Lines may jump between time steps | Each time step is drawn alone | Keep the viewer's tracking. |
| The label samples are small | 20 XML files and 37 days of GML | Run `vector_label_check.py` on the full archives in stage 0 |
| The NOAA analysis may end | A web search pointed to a proposal to stop the unified surface analysis. We did not confirm it | Check with NOAA before a long plan depends on new NOAA labels |

Open questions for Taylor:

1. Which style should the product follow, NOAA or TWC? The TWC style has more occlusions that end at triple points.
2. Can stage 0 run on OSCER now? It needs one inference pass over 2019 and CPU time.
3. Is the line decoder closed for good, or should it return if the grid route stalls?

### 15. How to reproduce

All code is on the branch `feature/spline-head-research`.

| File | Purpose |
| --- | --- |
| `src/fronts/data/csb.py` | Parse WPC coded surface bulletins into ordered lines |
| `src/fronts/data/pgen.py` | Read NOAA PGEN XML fronts with point order, stage, and `flipSide` |
| `src/fronts/line_labels.py` | Side, motion, junction, and resampling helpers for lines |
| `src/fronts/line_scoring.py` | The scorer in section 13 |
| `scripts/spline_head/fetch_csb.py`, `fetch_era5_wb2.py` | Download the public bulletins and ERA5 at 1.5 degree |
| `scripts/spline_head/label_check.py` | Section 3.2 and 3.3, bulletins |
| `scripts/spline_head/vector_label_check.py` | Section 3.2 and 3.3, XML and GML samples |
| `scripts/spline_head/oracle_vectorizer.py` | Section 4 |
| `scripts/spline_head/prototype.py` | Sections 7 and 9.1 |
| `scripts/spline_head/mirror_check.py` | Section 10.4 |
| `scripts/spline_head/figures.py` | The figures in `docs/figures/spline-head/` |

Each script has its command line in its first lines. `docs/spline-head-explainer.html` shows the figures with a
short explanation of each. The two diagrams are hand-written SVG files in the same figure folder. The data and results
are on the Spark under
`~/fronts-spline-head/` (`data/`, `labels/`, `out/`).

### 16. References

Fronts:

- Lagerquist, McGovern, Gagne 2019. Deep learning for spatially explicit prediction of synoptic-scale fronts.
  Weather and Forecasting 34. https://journals.ametsoc.org/view/journals/wefo/34/4/waf-d-18-0183_1.xml
- Biard, Kunkel 2019. Automated detection of weather fronts using a deep learning neural network.
  https://ascmo.copernicus.org/articles/5/147/2019/
- Niebler et al. 2022. Automated detection and classification of synoptic scale fronts from atmospheric data grids.
  https://wcd.copernicus.org/articles/3/113/2022/
- Justin et al. 2023. Toward operational real-time identification of frontal boundaries using machine learning.
  https://repository.library.noaa.gov/view/noaa/60534
- Justin, McGovern, Allen 2025. FrontFinder AI. https://repository.library.noaa.gov/view/noaa/70211
- WindBorne front events. https://api.windbornesystems.com/weather/version_1/events/about/
- Dravilas et al. 2026. SATFRONT. https://arxiv.org/abs/2610.42111
- Unified Surface Analysis Manual, 2013. https://www.nhc.noaa.gov/pdf/UASfcManualVersion1.pdf
- PGEN source: symbols on the left of the line path, and the `flipSide` flag.
  https://github.com/Unidata/awips2-ncep/tree/master/viz/gov.noaa.nws.ncep.ui.pgen
- WPC coded surface bulletin format. https://www.wpc.ncep.noaa.gov/html/read_coded_bull_hrtxt.html
- Iowa Environmental Mesonet bulletin archive. https://mesonet.agron.iastate.edu/api/1/nws/afos/list.json

Line drawing:

- HDMapNet. https://arxiv.org/abs/2107.06307
- VectorMapNet. https://arxiv.org/abs/2206.08920
- MapTR. https://arxiv.org/abs/2208.14437
- MapTRv2. https://arxiv.org/abs/2308.05736
- BeMapNet. https://arxiv.org/abs/2306.09700
- LaneGAP. https://arxiv.org/abs/2303.08815
- TopoNet. https://arxiv.org/abs/2304.05277
- CGNet. https://arxiv.org/abs/2407.11337
- Sat2Graph. https://arxiv.org/abs/2007.09547
- RNGDet++. https://arxiv.org/abs/2209.10150
- SAM-Road. https://arxiv.org/abs/2403.16051
- Relationformer. https://arxiv.org/abs/2203.10202
- L-CNN. https://arxiv.org/abs/1905.03246
- HAWP. https://arxiv.org/abs/2003.01663
- Pix2Seq. https://arxiv.org/abs/2109.10852
- DN-DETR. https://arxiv.org/abs/2203.01305
- Deformable DETR. https://arxiv.org/abs/2010.04159
