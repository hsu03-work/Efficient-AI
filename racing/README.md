# F1TENTH racing · Can a smaller policy still finish the lap?

**NCKU Efficient AI · Group 10** &nbsp; / &nbsp; [繁體中文](README.zh-TW.md) · [QAT implementation](qat.py) · [Results analysis](analysis.py) · [Course overview](../README.md)

Our PPO driver made a steering and speed decision every 50 ms. Even the original fast network took only 58.7 µs at p95 on our laptop. **How much could we shrink the driver before its behavior changed?**

Pruning cut the two actors from 1,044,617 to 2,421 parameters. INT8 then reduced their weight and bias storage from 9,152 to 2,528 bytes. At that point the FP32 networks were already so small that both INT8 versions took longer to run. The biggest cost on track was more crashes, while completed laps stayed close to 30.6 seconds.

**My contribution** was quantization-aware training (QAT) for both actors, checking the integer export, and comparing action errors with closed-loop racing performance. My teammates supplied the PPO driver, pruned checkpoints and calibrated PTQ baseline. The runnable example below uses generated inputs and weights. Team checkpoints, driving recordings, simulator code and slides stay outside this repository.

## From one driver to two

We used a scaled 417 m Catalunya track in the [F1TENTH simulator](https://github.com/f1tenth/f1tenth_gym). Each trial starts from rest at a different position. The driver receives vehicle state and upcoming track geometry. A crash, leaving the track or getting stuck ends the trial.

| Driver | Lookahead | Speed cap | Completion | Mean lap on finishes |
|---|---:|---:|---:|---:|
| Baseline | 16 m | 12 m/s | 93.0% | 35.53 s |
| Fast | 51 m | 20 m/s | 86.8% | 30.53 s |
| Hybrid | 16 or 51 m | 20 m/s | 91.6% | 30.58 s |

The team extended the observation from 400 to 608 values, learned speed limits for 128 track sections and increased the time penalty. PPO trained both the policy and the value network. At inference only the policy acts. The fast policy saved five seconds, but 87% of its failures occurred in the first 40 m.

For starts within 4 m of known trouble spots, a stable launch actor drives at least 20 m and hands off on a straight. The fast actor takes all remaining decisions. This rule, called **rz20**, used the launch actor in 224 of 1,000 trials. Only one network runs per step.

## Compression and final test

The team removed constant track widths, sampled fewer waypoints while preserving lookahead, pruned entire neurons, and distilled the smaller networks. The fast MLP went from `608 → 512 → 512 → 2` to `58 → 16 → 32 → 2`. The launch MLP went from `400 → 512 → 512 → 2` to `40 → 12 → 16 → 2`. Both PTQ and QAT started from those same pruned FP32 actors.

| Hybrid variant | Weights + biases | Finished / 1,000 | Mean lap | Fast p95 | Launch p95 |
|---|---:|---:|---:|---:|---:|
| Original FP32 | 4.18 MB | 916 | 30.58 s | 58.7 µs | 46.9 µs |
| **Pruned FP32** | 9,152 B | **922** | **30.57 s** | **5.1 µs** | **5.9 µs** |
| INT8 PTQ | **2,528 B** | 899 | 30.58 s | 6.8 µs | 6.3 µs |
| INT8 QAT | **2,528 B** | 895 | 30.59 s | 9.2 µs | 8.0 µs |

The results come from slides 16 and 29 of the team’s final presentation. Each row in the final comparison used the same 1,000 held-out starts on an **Intel Core i7-13620H**. Lap times count finishes only. The [three compressed variants](../racing.csv) form the comparison in the course overview.

- **Driving** used the full controller in the simulator. The fast actor's mid-lap crashes rose from 6 for pruned FP32 to 26 for PTQ and 28 for QAT.
- **Timing** isolated the network in ONNX Runtime, batch 1, one CPU thread, 2,000 warm-ups and 20,000 calls per actor. Feature gathering and tanh are included. The FP32 speed formula, controller and simulator are excluded. The two p95 values are separate.
- **Storage** counts 2,208 weights and 80 biases. FP32 takes `4 × (2208 + 80)` bytes. INT8 takes `2208 + 4 × 80` bytes because biases stay INT32. The parameter count also includes 133 speed parameters. Byte counts exclude those parameters, scale metadata, packaging and runtime memory.

**Decision.** On this CPU, keep pruned FP32 for latency and completion. If the weight budget is below 3 KB, the team chose PTQ. It fits the same budget as QAT, avoids gradient updates and measured lower p95. The four-finish difference alone does not establish a reliable advantage. Mobile and Jetson performance remain untested.

## What QAT learned

I used the pruned actors' normalized steering and speed commands as labels. The simulator was only needed for closed-loop evaluation of the resulting policies. Each actor had 8,192 recorded observations, grouped by episode before splitting. The training split set the input and activation scales. The PTQ comparator used the full calibration set for rescaling and calibrated rounding, so the fair driving comparison uses separate simulator starts.

The forward pass simulates rounding and clipping, with signed INT8 inputs and weights, unsigned 8-bit ReLU outputs and INT32 biases. A straight-through estimator passes gradients through rounding. With action error `e = student − teacher`, the objective was `mean(e² + 0.02 × |e|)`. The L1 term acts on the commands.

1. For 60 epochs, Adam updated floating-point weights, biases and scale multipliers.
2. Starting from the best development checkpoint, I froze weight codes for 40 more epochs and tuned biases and scales. Each phase decayed the learning rate from 2e-4 to 2e-6.
3. I selected each checkpoint by development RMSE + 0.25 × MAE before simulator evaluation. The export checks compare fake-quantized outputs with integer arithmetic.

![Development scores for both actors, with epochs 73 and 64 selected](assets/development.svg)

| Offline test | Train / dev / test | Initial MAE | QAT MAE | Reduction |
|---|---:|---:|---:|---:|
| Fast | 6,734 / 798 / 660 | 0.02214 | 0.01532 | 30.8% |
| Launch | 6,429 / 962 / 801 | 0.01941 | 0.01252 | 35.5% |

“Initial” is epoch zero of this QAT implementation, **separate from the team's calibrated PTQ**. The [offline test](data/offline.csv) measures imitation on fixed states. On track, a steering error changes the next state. Better imitation than initialization did not produce a completion advantage over PTQ. The experiment did not isolate the effect of the L1 term or individual runtime operators.

## Run locally

From the repository root, Python 3.9+ with the standard library is enough to recompute the reported deltas, check the selected epochs, and regenerate the chart.

```bash
python racing/analysis.py
python racing/plot.py
```

### Train on synthetic data

The CPU example uses randomly initialized teachers and generated observations with the same dimensions. It exercises both training phases and TorchScript export without team files. Its outputs test the implementation only. Recreating the lap table requires the original simulator, policies and evaluation starts.

```bash
# Linux x86-64 / WSL2, Python 3.10
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r racing/requirements.txt
python racing/qat.py --out racing/runs/demo
```

Use a fresh output directory. For each actor the script writes a training curve, test metrics, FP32 master weights, integer arrays and a scripted actor. It rejects an export with maximum action deviation ≥ 2e-5. The reference TorchScript implementation widens integer products to INT32. The separate ONNX benchmark used quantized matrix kernels.

For team members with the original handoff, use `python racing/qat.py --data /path/to/PRUNED_NEW_rz20 --out racing/runs/recorded`. The loader expects `models/{fast,launch}_folded_fp32.npz` and `calibration/{fast,launch}_calibration.npz`. It reads the pruned policies' `actions` labels. The original archive's `teacher_actions` field belongs to the earlier pruning experiment.

## Where the result stops

The simplified tire model permits excessive lateral force. The 30.58 s lap beat a 35.73 s physics estimate under a grip constraint, which limits its relevance to real driving. Across 22 other tracks the best hybrid completion was 14.5% using a general launch rule. One PPO training seed and 1,000 test starts measure different kinds of variability. A useful next experiment would compare the same actors on a target edge device and record energy per decision and peak memory alongside latency.
