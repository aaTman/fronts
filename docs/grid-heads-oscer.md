# Grid heads on the frozen FrontFinder v2.0.2: how to run them on OSCER

## Summary

This package trains three small grid outputs (centerline, junction map, symbol-side arrows) on the frozen FrontFinder
v2.0.2 network, then scores the lines they make against the rule step in use today. The same code already ran on the
Spark (Keras 3 on JAX, 0.25 degree WeatherBench2 inputs), and its scores are in `docs/grid-heads-results.md`. It has not
run on OSCER, so run the `check` stage first, and confirm the paths marked `CONFIRM` in `configs/grid_heads_v202.yaml`.
Open risks: the 27-channel recipe was inferred from the model, and the TensorFlow of the `schooner` environment may not
read a file saved by Keras 3.14.1.

## Appendix A: Full Draft

### 1. What you type

Run these on OSCER in bash. Replace `~/fronts` with your fronts clone.

```bash
ssh tman@sooner.oscer.ou.edu
cd ~/fronts
git fetch origin
git switch feature/grid-heads
pixi install -e schooner
```

If `pixi install` complains that `pixi.lock` is out of date, run it without `--locked`, then tell the agent so the lock
file gets committed.

Get the v2.0.2 weights if they are not on OSCER yet. This file is public.

```bash
mkdir -p /ourdisk/hpc/ai2es/tman/models/FrontFinder
curl -L -o /ourdisk/hpc/ai2es/tman/models/FrontFinder/v2.0.2.keras \
  https://huggingface.co/aaaTman/FrontFinder/resolve/v2.0.2/v2.0.2.keras
```

Open `configs/grid_heads_v202.yaml`. Fix every line marked `CONFIRM`: `model_path`, `labels.path`, `splines_dir`.
Also check `inputs.store_path` against the path in `configs/schooner_train_full_pretrained_3d.yaml`.

Run the check on a GPU node. It loads the model, reads a few real inputs, and tests the input recipe.

```bash
srun --partition=ai2es --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=01:00:00 \
  pixi run -e schooner python scripts/grid_heads/grid_heads_v202.py check
```

The check must end with `recipe ok`. If it stops with an error, stop and send the error text to the agent. Do not
submit the job.

Submit the job.

```bash
mkdir -p /ourdisk/hpc/ai2es/tman/logs
sbatch scripts/grid_heads/grid_heads_v202.sbatch
squeue -u tman
```

The job runs three stages: `targets`, `train`, `evaluate`. A stage is skipped when its output file exists, so you can
submit the job again after a failure. The logs are in `/ourdisk/hpc/ai2es/tman/logs/grid_heads_v202_<jobid>_out.txt`.

### 2. Bring the scores back

On the Mac, in fish:

```fish
mkdir -p ~/code/fronts-grid-heads/out/v202
scp 'tman@sooner.oscer.ou.edu:/ourdisk/hpc/ai2es/tman/grid_heads_v202/{metrics.json,train_log.json,drawings.pkl}' ~/code/fronts-grid-heads/out/v202/
```

`metrics.json` holds the line F1, triple points found, and symbol side for two pairs of distances (50 and 75 km, 100
and 150 km), for the heads and for the rule step on v2.0.2's own bands. The Spark run with the stand-in network wrote
the same fields, so the two files compare side by side.

### 3. What the code does

| Stage | What happens | Output |
| --- | --- | --- |
| `check` | Loads v2.0.2. Reads inputs at 12 times from 3 years. Tests that the model's own rescaling maps each channel into 0 to 1 | A log line `recipe ok` |
| `targets` | Reads the analyst XML files. Draws a one-cell centerline, a junction map (triple point, other join, free end), and a unit arrow that points to the symbol side, on the 0.25 degree CONUS grid | `times_<split>.npy`, `centre_<split>.npy`, `junctions_<split>.npy`, `arrows_<split>.npy` for each split |
| `train` | Freezes v2.0.2. Trains three small convolution heads on its last decoder features and its class probabilities. Keeps the weights with the lowest validation loss | `heads.weights.h5`, `train_log.json` |
| `evaluate` | Traces the heads into lines with `fronts.grid_trace`. Scores them on the test year. Tunes the thresholds on the validation year | `metrics.json`, `drawings.pkl` |

The baseline is the rule step of `frontfinder-app` (`splines.py`) on the v2.0.2 class probabilities. It uses the cold,
warm, stationary, and occluded classes (classes 1 to 4).

### 4. The 27-channel input recipe

The v2.0.2 file does not list its input names. The recipe in `fronts.grid_heads_v202` was read off the model's first
layer, which holds a scale and an offset for each channel (min-max rescaling: offset is minus the minimum times the
scale).

- Channels 0 to 23: six levels (1000, 925, 850, 700, 500, 300 hPa), and at each level equivalent potential
  temperature, u wind, v wind, specific humidity. The scale of the humidity channels rises from 36 to 275 as the
  level goes up, which fits the falling range of humidity.
- Channels 24 to 26: 10 m u wind, 10 m v wind, and geopotential at the surface. The scale of the last is 2.9e-5,
  which fits a range of about 35,000.
- The order is the order of `fronts.data.inputs.inputs_ds_to_dataarray`: levels outer, variables inner, then the
  single-level fields. It also matches the 24-channel manifest in `frontfinder-app`.

This is an inference. The `check` stage tests it: with the wrong order or the wrong fields, some channel rescales
outside 0 to 1 and the stage stops with the channel name. If you have the training config of v2.0.2, compare it to
`fronts.grid_heads_v202.LEVELS`, `LEVEL_VARIABLES`, and `SINGLE_VARIABLES`.

### 5. What I still need from you, and known risks

| Item | Why |
| --- | --- |
| Folder of the analyst XML files on OSCER (`labels.path`) | The fronts training reads raster targets, not lines. The heads need the lines |
| Path of a `frontfinder-app` clone (`splines_dir`) | The baseline scores use its rule step |
| The training config of v2.0.2 | To confirm the 27 channels. The `check` stage is a test, not a proof |
| Years of labels | The split is test 2019, validation 2018, and every other year with a file trains. Say if you want fewer years |

Risks:

- **Keras version.** v2.0.2 was saved by Keras 3.14.1. The `schooner` environment pins TensorFlow below 2.19. That may
  bring an older Keras that cannot read the file. The `check` stage prints the Keras version. If loading fails, tell
  the agent the version and the error.
- **TensorFlow path not run.** The code ran on Keras 3 with JAX on the Spark. It has not run with TensorFlow, which
  the `schooner` environment uses. The loss and head code use only `keras.ops`, so it should carry over. Expect to fix
  small errors in the first run.
- **Years v2.0.2 saw.** v2.0.2 drew sharper bands on the years it trained on than it will on new years. The heads
  train on those same years. Scores on 2019 show how much this matters. If 2019 is a training year of v2.0.2, say so,
  because then the test is too easy.
- **North only.** The Southern Hemisphere mirror check is not part of this package. The Spark run covers it with the
  stand-in network only.
- **Time.** I did not measure the run time. The Spark stand-in took about 5 minutes per epoch on a shared GPU. v2.0.2
  is larger and the grid is bigger, so expect longer. The job asks for 24 hours.
