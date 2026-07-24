# ASVspoof 2019 LA — LCNN Countermeasure

This repository contains a voice anti-spoofing countermeasure for the **Logical Access (LA)** partition of the [ASVspoof 2019](https://www.asvspoof.org/index2019.html) dataset.

The system performs binary classification between:

- `bonafide` — genuine speech;
- `spoof` — synthetic or voice-converted speech.

The project is implemented using the
[PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template)
and supports configuration through Hydra, experiment tracking with Weights & Biases, checkpointing, evaluation, and prediction export.

## Method overview

The processing pipeline is:

```text
FLAC recording
    ↓
fixed-length waveform preprocessing
    ↓
Blackman-window STFT
    ↓
log-power spectrum
    ↓
LightCNN with Max-Feature-Map activations
    ↓
spoof and bonafide logits
    ↓
continuous countermeasure score
    ↓
Equal Error Rate
```

The class mapping is fixed throughout the project:

```text
spoof    → 0
bonafide → 1
```

The model returns two logits:

```text
logits[:, 0] → spoof
logits[:, 1] → bonafide
```

The countermeasure score is calculated as:

```python
score = logits[:, 1] - logits[:, 0]
```

Therefore, a larger score indicates stronger support for the `bonafide` class.

## Model

The countermeasure is based on the LCNN architecture described in:

- *Light Convolutional Neural Network with Feature Genuinization for Detection of Synthetic Speech Attacks*;
- the ASVspoof comparative study referenced in the assignment.

The main model components are:

- two-dimensional convolutional layers;
- Max-Feature-Map activations;
- `1 × 1` and `3 × 3` convolutional blocks;
- four max-pooling stages;
- temporal adaptive average pooling to 24 frames;
- a fully connected MFM layer;
- dropout placed before the final Batch Normalization layer;
- a two-class output layer.

The default frontend produces tensors with shape:

```text
[B, 1, 863, 600]
```

where:

- `B` is the batch size;
- `863` is the number of frequency bins;
- `600` is the number of time frames.

The default frontend parameters are:

```text
sample rate:  16000 Hz
FFT size:     1724
window size:  1724
hop length:   130 samples
window:       Blackman
representation: log-power spectrum
```

## Project structure

```text
.
├── train.py
├── inference.py
├── calculate_eer.py
├── grading.py
├── requirements.txt
│
├── src
│   ├── configs
│   │   ├── lcnn.yaml
│   │   ├── lcnn_onebatch.yaml
│   │   ├── lcnn_tiny_overfit.yaml
│   │   ├── inference.yaml
│   │   └── ...
│   │
│   ├── datasets
│   │   ├── asvspoof.py
│   │   └── collate.py
│   │
│   ├── transforms
│   │   └── stft.py
│   │
│   ├── model
│   │   └── lcnn.py
│   │
│   ├── loss
│   │   └── cross_entropy.py
│   │
│   ├── metrics
│   │   ├── classification.py
│   │   └── eer.py
│   │
│   └── trainer
│       ├── trainer.py
│       └── inferencer.py
│
└── tests
    └── test_pipeline_shapes.py
```

The most important components are:

| Component | Purpose |
|---|---|
| `src/datasets/asvspoof.py` | Protocol parsing, FLAC loading, waveform cropping and padding |
| `src/transforms/stft.py` | Batched GPU-compatible STFT frontend |
| `src/model/lcnn.py` | LCNN and Max-Feature-Map implementation |
| `src/loss/cross_entropy.py` | Cross-Entropy loss wrapper |
| `src/metrics/eer.py` | Dataset-level EER calculation |
| `src/trainer/trainer.py` | Training and validation logic |
| `src/trainer/inferencer.py` | Evaluation inference and CSV export |

## Installation

### Local environment

Creating a separate environment is recommended.

Using `venv`:

```bash
python -m venv .venv
```

Linux or macOS:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

### Kaggle

Kaggle normally provides a compatible CUDA-enabled PyTorch installation. Reinstalling PyTorch may replace it with an incompatible build, so only install the missing packages:

```bash
pip install -q hydra-core wandb soundfile torchmetrics
```

Verify the environment:

```python
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

## Dataset

Download or attach the **ASVspoof 2019 LA** dataset.

The project requires separate audio directories and protocol files for:

- train;
- development;
- evaluation.

The audio directories should contain files such as:

```text
LA_T_1000137.flac
LA_D_1000265.flac
LA_E_1000147.flac
```

Each protocol row is expected to contain five whitespace-separated fields:

```text
speaker_id utterance_id unused attack_id label
```

Example:

```text
LA_0079 LA_T_1138215 - A06 spoof
LA_0079 LA_T_1271820 - - bonafide
```

### Finding paths in Kaggle

After attaching the dataset, inspect its directory structure:

```bash
find /kaggle/input -type f | head -100
```

To locate likely ASVspoof files:

```bash
find /kaggle/input -type f \
  | grep -Ei 'ASVspoof.*LA.*(train|dev|eval|protocol|flac)' \
  | head -100
```

The following configuration values must point to the actual dataset locations:

```text
paths.train_audio_dir
paths.train_protocol
paths.dev_audio_dir
paths.dev_protocol
paths.eval_audio_dir
paths.eval_protocol
```

Dataset paths are supplied through Hydra command-line overrides and are not committed to the repository.

## Smoke test

First, verify that the complete pipeline can run one training step.

```bash
python train.py \
  -cn=lcnn_onebatch \
  paths.train_audio_dir="PATH_TO_LA_TRAIN_FLAC" \
  paths.train_protocol="PATH_TO_TRAIN_PROTOCOL" \
  writer.run_name="lcnn_smoke" \
  trainer.override=true
```

The smoke configuration runs one batch, one forward pass, one backward pass, and one optimizer step. It uses deterministic preprocessing and disables dropout.

## Tiny-overfit test

Before full training, verify that the model can memorize a small balanced subset.

```bash
python train.py \
  -cn=lcnn_tiny_overfit \
  paths.train_audio_dir="PATH_TO_LA_TRAIN_FLAC" \
  paths.train_protocol="PATH_TO_TRAIN_PROTOCOL" \
  writer.run_name="lcnn_tiny_overfit" \
  trainer.override=true
```

The tiny-overfit configuration uses 32 spoof and 32 bonafide examples for 30 epochs. During a successful test:

- training loss should decrease substantially;
- training accuracy should approach `1.0`;
- no `NaN` or infinite values should appear.

Passing this test does not guarantee that the full pipeline is perfect, but failure usually indicates a problem in the data, model, loss, or optimization code.

## Training

Run full training on the train partition and evaluate after each epoch on the development partition:

```bash
python train.py \
  -cn=lcnn \
  paths.train_audio_dir="PATH_TO_LA_TRAIN_FLAC" \
  paths.train_protocol="PATH_TO_TRAIN_PROTOCOL" \
  paths.dev_audio_dir="PATH_TO_LA_DEV_FLAC" \
  paths.dev_protocol="PATH_TO_DEV_PROTOCOL" \
  writer.run_name="lcnn_balanced_seed1"
```

Common Hydra overrides:

```bash
dataloader.batch_size=4
trainer.n_epochs=15
trainer.early_stop=5
trainer.override=true
writer.mode=offline
```

For example:

```bash
python train.py \
  -cn=lcnn \
  paths.train_audio_dir="PATH_TO_LA_TRAIN_FLAC" \
  paths.train_protocol="PATH_TO_TRAIN_PROTOCOL" \
  paths.dev_audio_dir="PATH_TO_LA_DEV_FLAC" \
  paths.dev_protocol="PATH_TO_DEV_PROTOCOL" \
  dataloader.batch_size=4 \
  trainer.n_epochs=15 \
  trainer.early_stop=5 \
  writer.run_name="lcnn_balanced_seed1" \
  trainer.override=true
```

The appropriate batch size depends on the available GPU memory. Start with `dataloader.batch_size=4`, or omit the override to use the YAML default. On a T4 GPU, try `dataloader.batch_size=8` if it fits in memory.

Checkpoints are saved by the template under:

```text
saved/<run_name>/
```

The best checkpoint is saved as `model_best.pth` and selected by minimum development-set EER, with development loss as the tie-breaker:

```text
min dev_EER, then min dev_loss
```

With the default WandB writer, checkpoints are logged to the run files because `log_checkpoints` is enabled.

## Experiment tracking

Training is logged through Weights & Biases.

The main logged values include:

- training loss;
- development loss;
- training and development accuracy;
- development EER;
- learning rate;
- gradient norm.

Authenticate through the environment or the WandB login mechanism:

```bash
wandb login
```

Do not store API keys in source files, notebooks, or Git history.

## Inference

After training, use the best checkpoint to generate scores for the complete evaluation partition:

```bash
python inference.py \
  paths.eval_audio_dir="PATH_TO_LA_EVAL_FLAC" \
  paths.eval_protocol="PATH_TO_EVAL_PROTOCOL" \
  inferencer.from_pretrained="saved/lcnn_balanced_seed1/model_best.pth" \
  inferencer.output_filename="HSE_USERNAME.csv"
```

Replace `HSE_USERNAME` with the username from the official university email address.

The output file is saved to:

```text
data/saved/predictions/HSE_USERNAME.csv
```

The file contains two columns without a header:

```text
LA_E_1000147,3.827109
LA_E_1000273,-1.291419
```

The first column contains the utterance identifier. The second contains the continuous bonafide score.

## Local grading check

Place the official evaluation protocol next to `grading.py` under the expected name:

```text
ASVspoof2019.LA.cm.eval.trl.txt
```

Create the submission directory and copy the prediction file:

```bash
mkdir -p students_solutions
cp data/saved/predictions/HSE_USERNAME.csv students_solutions/
```

Run the provided grading script:

```bash
python grading.py
```

The prediction file should not be submitted until this command completes successfully.

## Code checks

Compile the source files:

```bash
python -m compileall \
  src \
  train.py \
  inference.py \
  calculate_eer.py \
  grading.py
```

Run the pipeline shape and backward tests:

```bash
python -m pytest tests/test_pipeline_shapes.py -q
```

Optional formatting and repository checks:

```bash
black .
isort .
pre-commit run --all-files
```

## Results

Results should only be added after completing an actual training run.

| Experiment | Frontend | Loss | Best dev EER, % | Eval EER, % |
|---|---|---|---:|---:|
| LCNN baseline | Blackman STFT log-power | Cross-Entropy | TBD | TBD |

The final report should use data exported from WandB or Comet ML. Training curves should be redrawn with `matplotlib` rather than inserted as screenshots of the tracking interface.

## Reproducibility

The following information should be recorded for every final experiment:

- random seed;
- dataset partitions;
- waveform length;
- STFT configuration;
- batch size;
- optimizer and learning rate;
- scheduler;
- number of epochs;
- best checkpoint;
- development and evaluation EER;
- hardware used for training.

## Credits

This project is built on the
[PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template),
which is based on modified versions of
[pytorch-template](https://github.com/victoresque/pytorch-template)
and
[asr_project_template](https://github.com/WrathOfGrapes/asr_project_template).

The project structure uses:

- [PyTorch](https://pytorch.org/) for model training;
- [Hydra](https://hydra.cc/) for configuration;
- [Weights & Biases](https://wandb.ai/) for experiment tracking.

## License

The underlying PyTorch Project Template is distributed under the MIT License. See [LICENSE](LICENSE) for details.
