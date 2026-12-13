# Spot It model training and selection

**Use E3b** (`results/resnet18-se4c6ex3/resnet18-layer4.best.pt`) for individual symbol crops. Its minimum validation loss was 0.0489 at epoch 20, with 95/96 correct (98.96%). The corresponding seed-123 stage reached 98.96% at its own loss minimum.

We trained a classifier that takes one cropped RGB symbol and assigns one of 57 original-deck labels. The development question was whether a compact network learned from scratch could match an ImageNet model adapted to our small dataset.

## Development data and boundaries

We used the team-collected original deck. Training had 296 crops from 23 photographs in 19 groups. Validation had 96 crops from 7 photographs in 6 groups. All 57 labels appear in training. Only 51 appear in validation. Hammer, hand, leaf, skull, sun and trebleclef have no validation examples. Each correct prediction changes validation accuracy by about 1.04 percentage points. Crops from the same group may be correlated.

The approved manifests had no duplicate resolved paths and no shared paths, source photos or group IDs across splits. Label indices matched the tier 1 mapping. We checked the SHA-256 values before and after each run. Only approved training and validation crops were read. Untracked duplicate images were excluded. Lizet independently confirmed held-out separation. We did not inspect held-out data, professor-provided evaluation images or previous experiment results.

## Why these architectures?

* **CustomCNN** uses three 3 × 3 convolution and ReLU blocks with max pooling. At 64 pixels the last 128 feature maps have an 8 × 8 grid. The first dense layer maps 8,192 inputs to 128 features. This provides a straightforward baseline with most of its parameters in the dense layer.
* **CustomCNNV2** adds BatchNorm after each convolution and pools each feature map to 2 × 2. The dense layer now takes 512 inputs. This supports multiple input sizes and cuts trainable parameters by 85.49%. The smaller grid can discard spatial detail. Several design changes occurred together, so the baseline comparison cannot identify a single cause.
* **SpotItResNet18** uses residual connections and cached official ImageNet weights. A new 512-to-57 linear layer learns the symbol labels. Stage a trains this head alone. Stage b restores the best head checkpoint, then updates layer4 and the head. Stage c restores the best stage b checkpoint, then updates layer3, layer4 and the head. Frozen BatchNorm layers retain their running statistics. Each stage starts with a fresh optimizer and independent stopping state.

## Training protocol

The existing loader converts each crop to RGB and resizes it to a square. Training applies random rotation, affine changes and color jitter. Validation uses deterministic resizing, tensor conversion and ImageNet channel normalization. Only training batches update weights.

Adam minimizes cross-entropy. Loss and top-1 accuracy are weighted by sample count. All checkpoints use the first minimum of ordinary validation cross-entropy, with early stopping after five consecutive epochs without improvement. Training metrics aggregate augmented batches while weights change. Validation uses one fixed end-of-epoch model, so a higher validation accuracy than training accuracy can occur.

E1–E3 establish baselines. E4 changes only CNN V2 resolution. E5 uses the lower-loss resolution and combines weight decay, training-only smoothing, a longer epoch budget and ReduceLROnPlateau (factor 0.5, patience 2, floor 0.000001). E6 repeats E3 and adds stage c. E7 repeats the strongest seed-42 configuration with seed 123. E7 was excluded from model selection. The 80% goal was descriptive and did not change the experiment plan.

## Experiment settings

| ID | Side | Seed | Batch | Max | Initial LR | Dropout | Decay | Smoothing | Schedule | Total | Trainable |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 | 64 | 42 | 32 | 30 | 0.001 | 0.3 | 0.0 | 0.0 | Off | 1,149,305 | 1,149,305 |
| E2 | 64 | 42 | 32 | 30 | 0.001 | 0.3 | 0.0 | 0.0 | Off | 166,713 | 166,713 |
| E3a | 224 | 42 | 16 | 20 | 0.001 | — | 0.0 | 0.0 | Off | 11,205,753 | 29,241 |
| E3b | 224 | 42 | 16 | 20 | 0.0001 | — | 0.0 | 0.0 | Off | 11,205,753 | 8,422,969 |
| E4 | 96 | 42 | 32 | 30 | 0.001 | 0.3 | 0.0 | 0.0 | Off | 166,713 | 166,713 |
| E5 | 96 | 42 | 32 | 40 | 0.001 | 0.3 | 0.0001 | 0.05 | Plateau | 166,713 | 166,713 |
| E6a | 224 | 42 | 16 | 20 | 0.001 | — | 0.0 | 0.0 | Off | 11,205,753 | 29,241 |
| E6b | 224 | 42 | 16 | 20 | 0.0001 | — | 0.0 | 0.0 | Off | 11,205,753 | 8,422,969 |
| E6c | 224 | 42 | 16 | 20 | 1e-05 | — | 0.0 | 0.0 | Off | 11,205,753 | 10,522,681 |
| E7a | 224 | 123 | 16 | 20 | 0.001 | — | 0.0 | 0.0 | Off | 11,205,753 | 29,241 |
| E7b | 224 | 123 | 16 | 20 | 0.0001 | — | 0.0 | 0.0 | Off | 11,205,753 | 8,422,969 |


## Results

The selected epoch minimizes validation loss. Peak accuracy may occur elsewhere. The train columns report the selected epoch's accumulated training metrics. Stage seconds measure elapsed time from the run-directory announcement or preceding stage completion to the stage summary, including checkpoint writes and any transition. Run times include process startup and shutdown. Checkpoint sizes use 1 MiB = 1,048,576 bytes.

| ID | Stage | Ran | Best | Train loss | Train acc. | Val. loss | Val. acc. | Peak val. (epoch) | Stage s | MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 | cnn | 30 | 29 | 1.6949 | 44.59% | 1.4589 | 51.04% | 51.04% (28) | 27.4 | 4.39 |
| E2 | cnn_v2 | 30 | 30 | 2.1954 | 30.41% | 2.2552 | 28.12% | 28.12% (30) | 29.1 | 0.65 |
| E3a | resnet18-frozen | 20 | 19 | 0.3024 | 98.99% | 0.6485 | 93.75% | 93.75% (19) | 39.3 | 42.83 |
| E3b | resnet18-layer4 | 20 | 20 | 0.0063 | 100.00% | 0.0489 | 98.96% | 98.96% (6) | 43.4 | 42.83 |
| E4 | cnn_v2 | 30 | 30 | 2.2281 | 26.01% | 2.2038 | 32.29% | 32.29% (29) | 34.8 | 0.65 |
| E5 | cnn_v2 | 39 | 34 | 2.3142 | 32.43% | 2.1326 | 28.12% | 32.29% (31) | 41.0 | 0.65 |
| E6a | resnet18-frozen | 20 | 19 | 0.3024 | 98.99% | 0.6485 | 93.75% | 93.75% (19) | 39.5 | 42.83 |
| E6b | resnet18-layer4 | 20 | 20 | 0.0063 | 100.00% | 0.0489 | 98.96% | 98.96% (6) | 42.0 | 42.83 |
| E6c | resnet18-layer3-layer4 | 20 | 20 | 0.0131 | 99.66% | 0.0651 | 97.92% | 97.92% (1) | 50.6 | 42.83 |
| E7a | resnet18-frozen | 20 | 20 | 0.2778 | 99.32% | 0.6781 | 87.50% | 87.50% (20) | 58.6 | 42.83 |
| E7b | resnet18-layer4 | 20 | 15 | 0.0102 | 100.00% | 0.0644 | 98.96% | 98.96% (9) | 53.2 | 42.83 |


Early stopping triggered for E5, E7b. All other stages reached their epoch limits.

| Run | Wall seconds | Status | Directory |
|---|---|---|---|
| E1 | 30.0 | complete | `results/cnn-2l7kvzpu` |
| E2 | 32.4 | complete | `results/cnn_v2-tdpe3cwf` |
| E3 | 86.0 | complete | `results/resnet18-se4c6ex3` |
| E4 | 37.5 | complete | `results/cnn_v2-ak8637j_` |
| E5 | 44.1 | complete | `results/cnn_v2-ue9vr44j` |
| E6 | 135.5 | complete | `results/resnet18-npw68uh6` |
| E7 | 115.4 | complete | `results/resnet18-0xv86eg1` |


## Interpretation

### What the CNNs learned

E1 had the strongest result from scratch. From epoch 1 to 29, validation loss fell from 4.0327 to 1.4589. At epoch 30 training accuracy rose to 50% while validation accuracy fell from 51.04% to 47.92%. A single reversal gives little evidence of sustained overfitting. The loss minimum preserves epoch 29.

E2 and E4 both reached their lowest validation loss at epoch 30. Their training accuracies at that point were only 30.41% and 26.01%. The curves suggest underfitting within this budget. Changing the side from 64 to 96 pixels improved the selected accuracy by four correct crops (27 to 31 of 96) and lowered loss from 2.2552 to 2.2038. That justified using 96 pixels for E5. The compact V2 saves parameters, but neither resolution caught E1.

E5 lowered minimum loss to 2.1326 and scored 27/96 at epoch 34. Loss measures how much probability the model puts on true labels, whereas accuracy counts winning labels. They can rank checkpoints differently. The scheduler reduced the rate after epoch 37, so only epochs 38 and 39 used 0.0005. The best loss preceded the reduction. Peak accuracy was 31/96 at epoch 39, when early stopping ended the run. The combined changes include a larger training budget. These runs cannot isolate the contributions of smoothing, decay or scheduling.

### Transfer learning

The frozen E3 head alone reached 90/96 with 29,241 trainable parameters. Its feature extractor still runs at inference, so the small trainable count understates deployment cost. E3b reached 95/96 while validation loss fell from 0.6485 at the best frozen checkpoint to 0.0489. Training accuracy reached 100%. Near-perfect training fit raises overfitting concerns, but the layer4 validation loss reached its minimum at the epoch limit. The small validation set limits what we can infer about generalization.

E6 repeated the first two stages with the same seed and matched E3's best losses and accuracies. The extended stage updated 2,099,712 additional parameters and took another 50.6 seconds. Its best validation loss was 0.0651 with 94/96 correct. Even after loss recovered late in the stage it remained above the layer4 minimum. Continuing training, changing the rate and unfreezing layer3 all occurred together, so this comparison cannot establish what unfreezing alone did.

### Which checkpoint to use

E3b and E6b tied. We kept E3b because it came from the shorter two-stage recipe. Its 11,205,753 total parameters and 224-pixel inputs are more expensive than the CNNs. If only compactness mattered, E5 would give the smallest architecture at its lowest observed loss, but it sacrifices 68 correct predictions compared with E3b on this split. E4 achieved higher top-1 accuracy than E5 at the same model size. E1 remains the stronger alternative trained from scratch.

### Reproducibility and limits

With seed 123 the frozen head reached 84/96, six fewer than seed 42. After layer4 fine-tuning both seeds reached 95/96 at their respective loss minima. Seed 123 had a higher loss by 0.0154 and selected epoch 15 instead of 20. Its loss then rose from 0.0644 to 0.0847 by epoch 20 while training accuracy remained at 100%. This suggests some late overfitting. The patience threshold coincided with the final scheduled epoch. E7 did not replace the original checkpoint.

The two seeds agree on the count correct, which does not show they made the same errors. Two runs on the same six validation groups cannot measure variation across new photos. Repeated use of this split for selection may make the result optimistic. The six missing classes, full-card detection and shared-symbol matching remain outside the demonstrated performance.


## Learning curves

Diamonds mark each run's minimum validation loss on every chart, including accuracy and learning rate. Panel numbers refer to the settings printed beneath each figure.

![Baseline losses. Each stage starts at epoch 1.](model_training_figures/baselines-loss.png)

Baseline losses. Each stage starts at epoch 1. Run order follows E1, E2, E3a, E3b.

![CNN V2 accuracy at 64 and 96 pixels.](model_training_figures/resolution-accuracy.png)

CNN V2 accuracy at 64 and 96 pixels. Run order follows E2, E4.

![Unregularized and combined strategies. Only validation uses identical loss definitions.](model_training_figures/strategy-loss.png)

Unregularized and combined strategies. Only validation uses identical loss definitions. Run order follows E4, E5.

![E5 learning rate used at each epoch.](model_training_figures/E5-learning_rate.png)

E5 learning rate used at each epoch. Run order follows E5.

![ResNet18 stages within E6. Each later stage starts from the preceding best weights.](model_training_figures/extended-loss.png)

ResNet18 stages within E6. Each later stage starts from the preceding best weights. Run order follows E6a, E6b, E6c.

![Selected stage across seeds 42 and 123.](model_training_figures/seeds-accuracy.png)

Selected stage across seeds 42 and 123. Run order follows E3b, E7b.

![Best seed-42 stage from each architecture.](model_training_figures/architectures-accuracy.png)

Best seed-42 stage from each architecture. Run order follows E1, E5, E3b.

## Reproduction

Use the repository root at commit `cbb1a86` with the approved data and existing `.venv`. The recorded environment was Python 3.12.5, PyTorch 2.15.0, torchvision 0.29.2, Matplotlib 3.11.2 and Apple MPS on an M1 Pro. ResNet training requires the official torchvision ResNet18 default weights in the local cache. Verify all three hashes first. Run commands sequentially only with permission. Each command creates a new directory. Hardware and randomized operations can affect reproducibility.

| Metadata | SHA-256 |
|---|---|
| train.csv | `eb5541f8bc59d3a3719062aee63996c3dca085c67a0f7818e2de408766eac92e` |
| val.csv | `6acfc76367e12ebfc094c441eee7c8a3a21ae7c62ea55f604135eabf966b7099` |
| class_mapping.json | `621d60f13144e48e457298ec494e058e534c0e912edf22a99f3348049e75c4c5` |


### E1

```bash
PYTHONPATH=src .venv/bin/python -B -u -m spotit.models.train --model cnn --batch-size 32 --epochs 30 --learning-rate 0.001 --patience 5 --seed 42 --device mps
```

### E2

```bash
PYTHONPATH=src .venv/bin/python -B -u -m spotit.models.train --model cnn_v2 --batch-size 32 --epochs 30 --learning-rate 0.001 --dropout 0.3 --input-size 64 --patience 5 --seed 42 --device mps
```

### E3

```bash
PYTHONPATH=src .venv/bin/python -B -u -m spotit.models.train --model resnet18 --batch-size 16 --epochs 20 --learning-rate 0.001 --fine-tune --fine-tune-learning-rate 0.0001 --fine-tune-epochs 20 --patience 5 --seed 42 --device mps
```

### E4

```bash
PYTHONPATH=src .venv/bin/python -B -u -m spotit.models.train --model cnn_v2 --batch-size 32 --epochs 30 --learning-rate 0.001 --dropout 0.3 --input-size 96 --patience 5 --seed 42 --device mps
```

### E5

```bash
PYTHONPATH=src .venv/bin/python -B -u -m spotit.models.train --model cnn_v2 --batch-size 32 --epochs 40 --learning-rate 0.001 --dropout 0.3 --input-size 96 --weight-decay 0.0001 --label-smoothing 0.05 --lr-scheduler --scheduler-factor 0.5 --scheduler-patience 2 --min-learning-rate 0.000001 --patience 5 --seed 42 --device mps
```

### E6

```bash
PYTHONPATH=src .venv/bin/python -B -u -m spotit.models.train --model resnet18 --batch-size 16 --epochs 20 --learning-rate 0.001 --fine-tune --fine-tune-learning-rate 0.0001 --fine-tune-epochs 20 --extended-fine-tune --extended-fine-tune-learning-rate 0.00001 --extended-fine-tune-epochs 20 --patience 5 --seed 42 --device mps
```

### E7

```bash
PYTHONPATH=src .venv/bin/python -B -u -m spotit.models.train --model resnet18 --batch-size 16 --epochs 20 --learning-rate 0.001 --fine-tune --fine-tune-learning-rate 0.0001 --fine-tune-epochs 20 --patience 5 --seed 123 --device mps
```

## Artifact index

| ID | Checkpoint | History |
|---|---|---|
| E1 | `results/cnn-2l7kvzpu/cnn.best.pt` | `results/cnn-2l7kvzpu/cnn.history.json` |
| E2 | `results/cnn_v2-tdpe3cwf/cnn_v2.best.pt` | `results/cnn_v2-tdpe3cwf/cnn_v2.history.json` |
| E3a | `results/resnet18-se4c6ex3/resnet18-frozen.best.pt` | `results/resnet18-se4c6ex3/resnet18-frozen.history.json` |
| E3b | `results/resnet18-se4c6ex3/resnet18-layer4.best.pt` | `results/resnet18-se4c6ex3/resnet18-layer4.history.json` |
| E4 | `results/cnn_v2-ak8637j_/cnn_v2.best.pt` | `results/cnn_v2-ak8637j_/cnn_v2.history.json` |
| E5 | `results/cnn_v2-ue9vr44j/cnn_v2.best.pt` | `results/cnn_v2-ue9vr44j/cnn_v2.history.json` |
| E6a | `results/resnet18-npw68uh6/resnet18-frozen.best.pt` | `results/resnet18-npw68uh6/resnet18-frozen.history.json` |
| E6b | `results/resnet18-npw68uh6/resnet18-layer4.best.pt` | `results/resnet18-npw68uh6/resnet18-layer4.history.json` |
| E6c | `results/resnet18-npw68uh6/resnet18-layer3-layer4.best.pt` | `results/resnet18-npw68uh6/resnet18-layer3-layer4.history.json` |
| E7a | `results/resnet18-0xv86eg1/resnet18-frozen.best.pt` | `results/resnet18-0xv86eg1/resnet18-frozen.history.json` |
| E7b | `results/resnet18-0xv86eg1/resnet18-layer4.best.pt` | `results/resnet18-0xv86eg1/resnet18-layer4.history.json` |


The directory `results/member2-cbb1a86` contains E1–E7 logs, `runs.json` for exact commands and elapsed seconds, `hashes.json` for the split, `verification.json` for checkpoint tests, `comparison.csv` for stage results and `plots.json` for all three PNGs per stage and comparison. The trainer stores epoch records in each history. Regenerate curves with explicit paths, for example

```bash
PYTHONPATH=src .venv/bin/python -B -m spotit.models.plot_history results/resnet18-se4c6ex3/resnet18-layer4.history.json --output-dir results/review-curves
```

The [handoff](model_handoff.md) lists the three principal checkpoint hashes and reconstruction code. See [the deliverable manifest](model_deliverables.json) for sizes and SHA-256 values. Keep the ignored results directory alongside the tracked report when sharing the full experiment record.
