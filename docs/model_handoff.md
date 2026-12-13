# Symbol classifier handoff for Mehek

Use **E3b** from `results/resnet18-se4c6ex3/resnet18-layer4.best.pt`. It is the seed-42 SpotItResNet18 checkpoint from stage `resnet18-layer4`, epoch 20. Its validation loss was 0.0489 with 98.96% accuracy on 96 development crops covering 51 of 57 classes. These figures concern individual crops. They do not measure card matching.

## Files

| ID | Checkpoint | Bytes | SHA-256 |
|---|---|---|---|
| E1 | `results/cnn-2l7kvzpu/cnn.best.pt` | 4605845 | `048f790914822575d9723d46a529a70d6d7d66fcde2c7278b31b7e0b20ee0169` |
| E5 | `results/cnn_v2-ue9vr44j/cnn_v2.best.pt` | 681940 | `071d0a0ef887340d346acf4cead09b7ab7ac70b5f2080936140d9d002c9a0551` |
| E3b | `results/resnet18-se4c6ex3/resnet18-layer4.best.pt` | 44907339 | `462ecce75bdd0e8f8ecff161a2a2659e8ee8c03a68f912e3f1eff2a651f1d051` |


The full [stage index](model_training_report.md#artifact-index) includes the frozen and intermediate alternatives. Results are ignored by Git. Transfer the original files over a team-only shared drive, preserve the relative paths and compare `shasum -a 256` against the table before loading.

## Input and output

The recommended input is float32 with shape `(N, 3, 224, 224)`. The original CNN uses 64 pixels, V2 uses its stored side and ResNet18 uses 224. Convert to RGB, resize with the supplied validation transform, scale to [0, 1], then subtract [0.485, 0.456, 0.406] and divide by [0.229, 0.224, 0.225] channel by channel. Apply preprocessing once. Do not use the random training transform.

Run from the repository root with `PYTHONPATH=src`. The following loader and crop helper were checked on CPU and MPS using synthetic inputs. The checkpoint supplies all weights, so inference does not need an ImageNet download. Use both `eval()` and inference mode. The model returns 57 raw logits per crop. Softmax across classes gives a score distribution. The largest probability is a confidence score and may be poorly calibrated.

```python
from pathlib import Path
import torch
from spotit.models.cnn import CustomCNN
from spotit.models.cnn_v2 import CustomCNNV2
from spotit.models.resnet import SpotItResNet18
from spotit.classes import get_idx_to_class
from spotit_dataset import get_spotit_transforms, IMAGENET_MEAN, IMAGENET_STD

def restore(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    labels = {str(i): name for i, name in get_idx_to_class(1).items()}
    assert ck["num_classes"] == len(labels) == 57 and ck["class_mapping"] == labels
    assert ck["color_mode"] == "RGB"
    assert ck["normalization"] == {"mean": IMAGENET_MEAN, "std": IMAGENET_STD}
    arch = ck["architecture"]
    if arch == "CustomCNNV2":
        model = CustomCNNV2(num_classes=57, dropout=ck["dropout"])
    elif arch == "CustomCNN":
        model = CustomCNN(num_classes=57)
    elif arch == "SpotItResNet18":
        model = SpotItResNet18(num_classes=57, pretrained=False, freeze_backbone=False)
    else:
        raise ValueError(arch)
    side = ck["input_shape"][-1]
    assert ck["input_shape"] == [3, side, side]
    assert side in {"CustomCNN": [64], "CustomCNNV2": [64, 96, 128],
                    "SpotItResNet18": [224]}[arch]
    model.load_state_dict(ck["model_state_dict"], strict=True)
    _, transform = get_spotit_transforms(side)
    return model.to(device).eval(), transform, labels

@torch.inference_mode()
def classify_crop(crop, model, transform, labels):
    batch = transform(crop.convert("RGB")).unsqueeze(0)
    logits = model(batch.to(next(model.parameters()).device))
    assert logits.shape == (1, 57) and torch.isfinite(logits).all()
    confidence, index = logits.softmax(dim=1)[0].max(dim=0)
    return labels[str(index.item())], confidence.item()

device = "mps" if torch.backends.mps.is_available() else "cpu"
model, transform, labels = restore(Path("results/resnet18-se4c6ex3/resnet18-layer4.best.pt"), device)
# For a PIL image containing one authorized symbol crop:
# label, confidence = classify_crop(crop, model, transform, labels)
```

## Checkpoint dictionary

Top-level keys are `architecture`, `best_epoch`, `class_mapping`, `color_mode`, `dataset`, `dropout`, `initialization`, `input_shape`, `learning_rate`, `model_state_dict`, `next_learning_rate`, `normalization`, `num_classes`, `stage`, `trainable_parameters`, `training`, `validation`, `versions`.

* `model_state_dict` maps parameter and buffer names to CPU tensors. Load strictly. Training flags and optimizer state are not included.
* `class_mapping` maps stringified zero-based indices to names. `input_shape` is [channels, height, width]. `normalization` contains `mean`, `std`.
* `training` contains `batch_size`, `device`, `epochs`, `label_smoothing`, `learning_rate`, `loss`, `lr_scheduler`, `min_learning_rate`, `optimizer`, `patience`, `scheduler_factor`, `scheduler_patience`, `seed`, `selection_metric`, `validation_loss`, `weight_decay`.
* `dataset` contains `class_coverage`, `manifest_sha256`, `train_samples`, `validation_samples`. Coverage uses train and validation lists. Manifest hashes are keyed by the three filenames in the report.
* `validation` contains `accuracy`, `loss`, `samples`. Accuracy is a fraction. The top-level learning rates describe the selected epoch and the next scheduled rate. `initialization` identifies random weights, ImageNet or the preceding best checkpoint. `versions` contains `torch`, `torchvision`.

## Class indices

| Index | Symbol | Index | Symbol | Index | Symbol |
|---|---|---|---|---|---|
| 0 | anchor | 19 | exclamationpoint | 38 | lips |
| 1 | apple | 20 | eye | 39 | lock |
| 2 | babybottle | 21 | fire | 40 | moon |
| 3 | basketball | 22 | flower | 41 | pencil |
| 4 | bird | 23 | fourleafclover | 42 | questionmark |
| 5 | cactus | 24 | ghost | 43 | scissors |
| 6 | candle | 25 | gingerbreadman | 44 | skull |
| 7 | cap | 26 | greensplats | 45 | snowflake |
| 8 | car | 27 | hammer | 46 | snowman |
| 9 | carrot | 28 | hand | 47 | spider |
| 10 | cat | 29 | heart | 48 | spiderweb |
| 11 | cheese | 30 | icecube | 49 | stopsign |
| 12 | clock | 31 | igloo | 50 | sun |
| 13 | clown | 32 | key | 51 | sunglasses |
| 14 | compassrose | 33 | knight | 52 | tortoise |
| 15 | dinosaur | 34 | ladybug | 53 | trebleclef |
| 16 | dog | 35 | leaf | 54 | tree |
| 17 | dolphin | 36 | lightbulb | 55 | water |
| 18 | dragon | 37 | lightning | 56 | zebra |


The classifier takes one isolated symbol. Crop association, shared-symbol matching, held-out evaluation and bounding-box visualization remain with Member 3.
