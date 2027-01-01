# Efficient AI | Compression under task constraints

**PyTorch · INT8 · Model pruning** &nbsp; / &nbsp; NCKU coursework

I evaluated compression on two tasks with different success criteria. On CIFAR-10, a pruned ResNet-50 recovered baseline accuracy with **84.23% fewer parameters**. In autonomous racing, INT8 training reduced weight storage by **72.38%**, but the smaller policies had higher tail latency on our CPU.

The analysis below compares three racing policies across **3,000 final simulation runs** and tracks classifier accuracy through pruning and fine-tuning.

## 01 &nbsp; Autonomous racing | Team project

[**F1TENTH case study**](racing/README.md) · [繁體中文](racing/README.zh-TW.md) · [QAT code](racing/qat.py) · [Run the demo](racing/README.md#train-on-synthetic-data)

**My contribution** was quantization-aware training (QAT) of the pruned driving policies. The team supplied the pruned FP32 policies and the PTQ comparison.

I replayed recorded driving states and used the pruned FP32 actors’ actions as targets. During fine-tuning, fake quantization simulated INT8 rounding. The loss combined mean squared error with 0.02 times the L1 loss. Training ran for 100 epochs with the learning rate decreasing from 0.0002 to 0.000002. This stage used supervised action matching.

### Final test · 1,000 runs per model · Intel Core i7-13620H

| Model | Weight bytes | Completion | Mean lap | Fast actor p95 | Launch actor p95 |
|---|---:|---:|---:|---:|---:|
| Pruned FP32 | 9,152 | 92.2% | 30.57 s | 5.1 µs | 5.9 µs |
| INT8 PTQ | 2,528 | 89.9% | 30.58 s | 6.8 µs | 6.3 µs |
| INT8 QAT | 2,528 | 89.5% | 30.59 s | 9.2 µs | 8.0 µs |

All three variants have 2,421 parameters. QAT cut weight storage by 72.38% relative to pruned FP32. Completion fell by 2.7 percentage points and both p95 measurements increased. With this CPU and no strict storage limit, I would keep pruned FP32. Under a hypothetical 3 KB weight budget, I would choose PTQ based on the measured latency. Four additional finishes in 1,000 runs are weak evidence for a reliability advantage.

The table uses the team’s final test split. Validation scores used during model selection are excluded. Weights refer to stored weight data, not peak runtime memory.

## 02 &nbsp; ResNet-50 | CIFAR-10

I applied sparsity training, channel pruning and fine-tuning. Each stage below uses its last recorded test result on 10,000 images.

| Stage | Parameters | Correct | Accuracy |
|---|---:|---:|---:|
| Before pruning | 23,513,162 | 9,013 | 90.13% |
| After channel pruning | 3,707,564 | 3,458 | 34.58% |
| After fine-tuning | 3,707,564 | 9,023 | 90.23% |

Fine-tuning recovered baseline accuracy with **84.23% fewer parameters**. The 0.10 percentage point difference represents ten images in one run. Repeated trials would be needed to establish an improvement.

## Check the results

Run `python compare.py` with Python 3.9+ to recompute changes from [racing.csv](racing.csv) and [pruning.csv](pruning.csv). This summary uses the team’s final presentation and EAI Lab 2 notebook outputs. The racing folder includes my QAT implementation and a synthetic example. Course materials, team checkpoints and driving recordings remain private.
