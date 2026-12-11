# Model Development — Initial Smoke Tests

## 1. Objective

The purpose of these experiments was to verify the functionality of the CustomCNN and ResNet18 training pipelines before conducting full training experiments. The smoke tests also verified transfer learning, partial fine-tuning, checkpoint generation, dataset separation, and GPU compatibility.

## 2. Development Environment

- Hardware: Apple M1 Pro
- Training device: Apple MPS
- PyTorch: 2.15.0
- torchvision: 0.29.2
- Random seed: 42
- Optimizer: Adam
- Loss function: Cross-entropy
- Checkpoint selection: Lowest validation loss

## 3. Dataset

The experiments used independently collected development data prepared by Member 1.

| Dataset property | Value |
|---|---:|
| Training samples | 224 |
| Validation samples | 48 |
| Expected classes | 57 |
| Training class coverage | 57/57 |
| Validation class coverage | 31/57 |

Training and validation manifests were checked for overlapping filepaths, source photographs, group IDs, duplicate image paths, and inconsistent class labels.

Random augmentation was applied exclusively to training samples. Validation used deterministic transformations without updating model parameters or BatchNorm statistics.

No internal test images or professor-provided evaluation images were used.

## 4. Experimental Configurations

| Parameter | Custom CNN | Frozen ResNet18 | Fine-Tuned ResNet18 |
|---|---:|---:|---:|
| Input resolution | 64 × 64 | 224 × 224 | 224 × 224 |
| Epochs | 1 | 1 | 1 |
| Batch size | 32 | 16 | 16 |
| Learning rate | 0.001 | 0.001 | 0.0001 |
| Trainable parameters | 1,149,305 | 29,241 | 8,422,969 |
| Early stopping patience | 5 | 5 | 5 |

The CustomCNN was initialized with random weights. ResNet18 was initialized with pretrained ImageNet weights, with its backbone initially frozen.

Partial fine-tuning restored the best frozen-backbone checkpoint before unfreezing the final residual stage (`layer4`) and initializing a new optimizer.

## 5. Experimental Results

| Model | Training Loss | Training Accuracy | Validation Loss | Validation Accuracy |
|---|---:|---:|---:|---:|
| Custom CNN | 4.077741 | 1.79% | 4.059529 | 0.00% |
| Frozen ResNet18 | 4.284922 | 4.02% | 4.145785 | 4.17% |
| Partially Fine-Tuned ResNet18 | 3.452591 | 17.86% | 3.491739 | 18.75% |

### Execution Time

| Experiment | Elapsed Wall Time |
|---|---:|
| Custom CNN | 8.110 seconds |
| ResNet18 (both stages) | 9.299 seconds |
| Total | 17.409 seconds |

All three training stages completed successfully on Apple MPS.

## 6. Verification

The following functionality was verified during smoke testing:

- Successful end-to-end training for both model architectures.
- Finite training and validation loss values.
- Correct training and validation sample counts.
- Separate training and validation operations.
- Successful generation of model checkpoints and training histories.
- Successful checkpoint reconstruction and loading on CPU without downloading pretrained weights again.
- Correct gradient and parameter updates during partial fine-tuning.
- Preservation of frozen backbone parameters.
- Correct BatchNorm behavior in frozen and trainable layers.
- Consistent dataset manifest hashes across all experiments.
- Correct serialization of model configurations and dataset metadata.

## 7. Dataset Reproducibility

The following SHA-256 hashes identify the dataset manifests used in these experiments.

**train.csv**

`8a447957a37ee1f8a3fe1659856d192d11313e0d5abee11e02f310637941bfbd`

**val.csv**

`d88a7891f7b469d578fc159cf491adbd6415046004a168f9e34d8f58d540106e`

**class_mapping.json**

`621d60f13144e48e457298ec494e058e534c0e912edf22a99f3348049e75c4c5`

These hashes were consistent across all three training stages.

## 8. Generated Artifacts

Each training stage generated a model checkpoint and a JSON training history.

| Stage | Checkpoint | Training History |
|---|---|---|
| Custom CNN | `cnn.best.pt` | `cnn.history.json` |
| Frozen ResNet18 | `resnet18-frozen.best.pt` | `resnet18-frozen.history.json` |
| Fine-Tuned ResNet18 | `resnet18-layer4.best.pt` | `resnet18-layer4.history.json` |

All generated artifacts are stored locally in the ignored `results/` directory. Temporary model weights are not committed to GitHub.

## 9. Limitations

These experiments were conducted to verify the training infrastructure rather than establish final model performance.

The current dataset contains approximately four training samples per class on average, which may limit the models' ability to generalize. Additionally, the validation split represents only 31 of the 57 expected classes.

Although partial fine-tuning produced higher preliminary validation accuracy, this configuration also received an additional training epoch. Therefore, the current results are insufficient to establish a definitive architecture ranking.

Further training and validation experiments are required.

## 10. Next Steps

- Conduct full training experiments for both architectures.
- Investigate transfer learning and partial fine-tuning performance.
- Analyze training and validation loss and accuracy curves.
- Identify potential overfitting and underfitting.
- Experiment with appropriate hyperparameters using development data only.
- Select model checkpoints based on validation performance.
- Document model design choices and experimental results.
- Prepare trained model weights and loading instructions for Member 3.

All smoke-test weights and metrics are preliminary and should not be interpreted as final model performance.