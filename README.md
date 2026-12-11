# Machine-Learning-Neural-Network---HW3-Shira-Tankus

## Task 1 — CIFAR-10 classification

Install the dependencies and run both models on CPU:

```bash
python -m pip install torch torchvision numpy matplotlib scikit-learn
python task1.py --device cpu
```

The script downloads CIFAR-10 if needed. By default, it evaluates four
configurations per model using three stratified folds, with 15 epochs per fit
and seed 42. It retrains each selected configuration on the full training split
and evaluates it on the official test split. Use `--model mlp` or `--model cnn`
to run one architecture. New runs save their results in `outputs/task1/` by
default. Use `--out-dir` to choose another destination.

The saved 15-epoch CPU results used in the report are available below.

| Model | Test accuracy | Summary | Hyperparameter search | First-layer weights |
| --- | ---: | --- | --- | --- |
| MLP | 57.98% | [JSON](outputs/mlp_full/mlp_summary.json) | [CSV](outputs/mlp_full/mlp_hyperparam_search.csv) | [PNG](outputs/mlp_full/mlp_first_layer_weights.png) |
| CNN | 74.67% | [JSON](outputs/cnn_full/cnn_summary.json) | [CSV](outputs/cnn_full/cnn_hyperparam_search.csv) | [PNG](outputs/cnn_full/cnn_first_layer_kernels.png) |


## Task 2 — CNN size, overfitting, and regularization

[`task2.py`](task2.py) compares four CIFAR-10 classifiers on the same stratified split within each run. The configurations are a small CNN (68,194 parameters), a large CNN (240,058 parameters), the large CNN with dropout (`p=0.5`), and the large CNN with L2 weight decay (`0.001`). The official test set was held out.

Overfitting onset was recorded at the start of the first three consecutive epochs in which validation loss was at least `0.05` higher and training loss at least `0.05` lower than at the epoch with the lowest validation loss so far.

To reproduce the main run on CPU, use the same dependencies listed for Task 1. The command below saves the new results in a separate folder.

```bash
python task2.py --device cpu --train-size 15000 --val-size 5000 \
  --epochs 30 --out-dir outputs/task2_reproduction
```

| Run | Training / validation images | Epochs | Plot | Metrics | Summary |
| --- | ---: | ---: | --- | --- | --- |
| Initial | 6,000 / 3,000 | 24 | [PNG](outputs/task2/run1_6k_24epochs/learning_curves.png) | [CSV](outputs/task2/run1_6k_24epochs/learning_curves.csv) | [JSON](outputs/task2/run1_6k_24epochs/summary.json) |
| Main | 15,000 / 5,000 | 30 | [PNG](outputs/task2/run2_15k_30epochs/learning_curves.png) | [CSV](outputs/task2/run2_15k_30epochs/learning_curves.csv) | [JSON](outputs/task2/run2_15k_30epochs/summary.json) |
| Follow-up | 25,000 / 10,000 | 30 | [PNG](outputs/task2/run3_25k_30epochs/learning_curves.png) | [CSV](outputs/task2/run3_25k_30epochs/learning_curves.csv) | [JSON](outputs/task2/run3_25k_30epochs/summary.json) |

In the main run, the large CNN with dropout had the highest final validation accuracy (75.56%) and lowest final validation loss (0.839). It also led on both metrics in the follow-up run.


## Task 3 — CIFAR-10 data augmentation

[`task3.py`](task3.py) compares the Part 1 CNN trained with and without
data augmentation. Both conditions use the same 50,000 source images and
100,000 training examples per epoch for 15 epochs. In the clean condition,
each original is presented twice. In the augmented condition, each
original is presented once, alongside one randomly transformed version.
The five transformations are random cropping, rotation, zooming and
resizing, horizontal flipping, and vertical flipping.

On the unaugmented CIFAR-10 test set, accuracy increased from **78.25%**
to **79.93%** with augmentation, a gain of **1.68 percentage points**.

- [Augmentation examples](outputs/task3/augmentation_examples.png)
- [Test confusion matrices](outputs/task3/test_confusion_matrices.png)
- [Summary and per-class results](outputs/task3/summary.json)

To reproduce the comparison on CPU with the dependencies listed for Task 1:

```bash
python task3.py --device cpu --train-size 50000 --epochs 15 \
  --threads 8 --out-dir outputs/task3_reproduction
```


## Task 4 — Hybrid CNN–MLP

[`task4.py`](task4.py) combines the Part 1 CNN's convolutional blocks with
a separate MLP branch that processes the same image. The two feature
vectors are concatenated and passed to a shared classifier.

The hybrid achieved **77.34% test accuracy**, compared with **74.67%**
for the Part 1 CNN and **57.98%** for the Part 1 MLP. The hybrid gained
2.67 percentage points over the CNN with about 6.9 times as many
trainable parameters. The baseline scores are from the saved Part 1 runs.

- [Architecture diagram](outputs/task4/architecture.png)
- [Comparison table](outputs/task4/comparison.csv)
- [Training and test summary](outputs/task4/summary.json)

To reproduce the hybrid run on CPU with the Task 1 dependencies:

```bash
python task4.py --device cpu --epochs 15 --threads 8 \
  --out-dir outputs/task4_reproduction
```
