# LLMPecker

<img src="fig/overview.png" alt="LLMPecker workflow for estimating the prediction period, predicting accuracy, and scheduling block retraining" width="100%">

## Table of contents

- [1 Introduction](#1-introduction)
- [2 How to get started](#2-how-to-get-started)
  * [2.1 Setup](#21-setup)
  * [2.2 Usage](#22-usage)
- [3 Supported models and datasets in different applications](#3-supported-models-and-datasets-in-different-applications)
  * [3.1 Image classification](#31-image-classification)
  * [3.2 Semantic segmentation](#32-semantic-segmentation)
  * [3.3 Object detection](#33-object-detection)
  * [3.4 Speech recognition](#34-speech-recognition)
  * [3.5 Dialogue generation](#35-dialogue-generation)
  * [3.6 Multimodal classification](#36-multimodal-classification)
- [4 Supported baselines](#4-supported-baselines)
- [5 Experiment settings](#5-experiment-settings)
  * [5.1 Image classification](#51-image-classification)
  * [5.2 Semantic segmentation](#52-semantic-segmentation)
  * [5.3 Object detection](#53-object-detection)
  * [5.4 Speech recognition](#54-speech-recognition)
  * [5.5 Dialogue generation](#55-dialogue-generation)
  * [5.6 Multimodal workloads](#56-multimodal-workloads)
- [6 Experiments](#6-experiments)
  * [6.1 Main workloads](#61-main-workloads)
  * [6.2 Generalization across data modalities](#62-generalization-across-data-modalities)
  * [6.3 Generalization across model architectures](#63-generalization-across-model-architectures)
  * [6.4 Results](#64-results)
- [7 Repository layout](#7-repository-layout)

## 1 Introduction

LLMPecker is a predictive, block-grained retraining framework for edge inference under continuous distribution drift. It uses historical streams to estimate how retraining affects future inference accuracy. During online inference, LLMPecker jointly selects the model blocks to update and their retraining start times and durations under inference latency and GPU resource constraints.

This repository provides workload runners for image classification, semantic segmentation, object detection, speech recognition, dialogue generation, and multimodal classification. It also includes generalization experiments across four data modalities and six text classification architectures.

## 2 How to get started

### 2.1 Setup

**Requirements**

- Linux x86-64 for the wheels used below
- Python 3.8.5
- PyTorch 1.12.1 and torchvision 0.13.1
- NVIDIA GPU and a CUDA-compatible PyTorch build for GPU experiments. The example uses CUDA 11.3 wheels.
- A compiler, SoX, and libsndfile if required by the NeMo ASR dependencies

**Preparing the virtual environment**

1. Create and activate a Conda environment.

   ```shell
   conda create -n llmpecker python=3.8.5 pip
   conda activate llmpecker
   ```

2. Install PyTorch and torchvision. Select a build compatible with your device. [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/)

   ```shell
   python -m pip install "pip<24.1"
   python -m pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 \
     --extra-index-url https://download.pytorch.org/whl/cu113
   ```

3. Clone the repository and install the dependencies for all experiments.

   ```shell
   git clone https://github.com/LINC-BIT/LLMPecker.git
   cd LLMPecker
   python -m pip install -r requirements.txt
   ```

### 2.2 Usage

Run LLMPecker or a baseline from the repository root.

```text
python scripts/run_experiment.py WORKLOAD llmpecker profile [--smoke]
python scripts/run_experiment.py WORKLOAD llmpecker run [--smoke]
python scripts/run_experiment.py WORKLOAD METHOD [--smoke]
```

**Arguments**

- `WORKLOAD` selects the application and setting, such as `image_classification_da` or `speech_recognition_cl`. [Supported models and datasets](#3-supported-models-and-datasets-in-different-applications)
- `METHOD` selects a baseline, such as `source-only` or `proceed`. [Supported baselines](#4-supported-baselines)
- `profile` fits the accuracy predictor on historical streams, calibrates its uncertainty threshold, and profiles block retraining.
- `run` loads the profile and evaluates the schedules selected by LLMPecker.
- `--smoke` reduces the stream, sample counts, and number of profiled blocks. Use matching options for profiling and replay.

For example, prepare the GTSRB stream and a source-trained ViT checkpoint, then run the following commands. [Image classification setup](#51-image-classification)

```bash
python scripts/run_experiment.py image_classification_da llmpecker profile --smoke
python scripts/run_experiment.py image_classification_da llmpecker run --smoke
python scripts/run_experiment.py image_classification_da source-only --smoke
```

Run `python scripts/run_experiment.py --help` for launcher options and `python -m llmpecker.run --help` for LLMPecker profiling and replay options.

## 3 Supported models and datasets in different applications

Domain adaptation (DA) adapts to unlabeled target data. Continual learning (CL) uses available target labels. The workload names below are the arguments accepted by the launcher.

### 3.1 Image classification

| Workload | Setting | Source and target data | Model | Metric |
| --- | --- | --- | --- | --- |
| `image_classification_da` | DA | SYNSIGNS to GTSRB with weather and illumination changes | ViT-B/16 | Accuracy |
| `image_classification_cl` | CL | SYNSIGNS initialization to GTSRB sign-class groups | ViT-B/16 | Accuracy |

Dataset downloads. [SYNSIGNS](https://github.com/GRAAL-Research/domain_adversarial_neural_network) · [GTSRB](https://benchmark.ini.rub.de/gtsrb_dataset.html)

### 3.2 Semantic segmentation

| Workload | Setting | Source and target data | Model | Metric |
| --- | --- | --- | --- | --- |
| `semantic_segmentation_da` | DA | GTA5 to transformed Cityscapes | SegFormer-B2 | mIoU |

Dataset downloads. [GTA5](https://download.visinf.tu-darmstadt.de/data/from_games/) · [Cityscapes](https://www.cityscapes-dataset.com/downloads/)

### 3.3 Object detection

| Workload | Setting | Source and target data | Model | Metric |
| --- | --- | --- | --- | --- |
| `object_detection_da` | DA | Daytime BDD100K to BDD100K with weather and illumination changes | Faster R-CNN | mAP@0.5 |

Dataset download. [BDD100K](https://www.bdd100k.com/)

### 3.4 Speech recognition

| Workload | Setting | Source and target data | Model | Metric |
| --- | --- | --- | --- | --- |
| `speech_recognition_da` | DA | Clean LibriSpeech to speaker, speed, noise, and volume changes | Conformer-L CTC | 1 − WER |
| `speech_recognition_cl` | CL | LibriSpeech to labeled speaker and acoustic-condition groups | Conformer-L CTC | 1 − WER |

Dataset download. [LibriSpeech](https://www.openslr.org/12)

### 3.5 Dialogue generation

| Workload | Setting | Source and target data | Model | Metric |
| --- | --- | --- | --- | --- |
| `dialogue_generation_da` | DA | MultiWOZ 2.4 Taxi to other service domains | TinyLlama | BLEU |

Dataset download. [MultiWOZ 2.4](https://github.com/smartyfh/MultiWOZ2.4)

### 3.6 Multimodal classification

| Workload | Setting | Source and target data | Model | Metric |
| --- | --- | --- | --- | --- |
| `multimodal_da` | DA | BDD100K driver-attention stream with domain changes | ViLT | Top-1 accuracy |
| `multimodal_cl` | CL | CrisisMMD humanitarian classification across event domains | ViLT | Top-1 accuracy |

Dataset downloads. [BDD100K](https://www.bdd100k.com/) · [CrisisMMD](https://crisisnlp.qcri.org/crisismmd)

## 4 Supported baselines

| Method | Launcher argument | Setting |
| --- | --- | --- |
| Source-only | `source-only` | DA and CL |
| CoTTA | `cotta` | DA |
| AdaShadow | `adashadow` | DA |
| L2A | `l2a` | CL |
| AdaShift | `adashift` | DA |
| MCD-DD | `mcd-dd` | DA and CL |
| MMD-UDA | `mmd-uda` | DA |
| PROCEED | `proceed` | DA and CL |
| PHT | `pht` | DA and CL |
| DDG-DA | `ddg-da` | DA and CL |

The earlier risk-based adaptation method runs on all nine workloads with the `risk-controller` argument. The implementations are grouped by method. [Baseline code](baselines/)

## 5 Experiment settings

Run the setup commands from the repository root. A compatible source checkpoint can be reused for replay. Set `CUDA_VISIBLE_DEVICES` to select a GPU. Set `DA_GPU_IDX` or `CL_GPU_IDX` to the physical GPU index reported by `nvidia-smi` for baseline resource monitoring.

### 5.1 Image classification

Extract GTSRB into `data/raw/gtsrb/Final_Training/Images/<class>/`. Extract SYNSIGNS so that `train/` and `train_labelling.txt` are under `data/raw/synsigns/`. The preparation command builds class subdirectories for source training.

```bash
huggingface-cli download google/vit-base-patch16-224 config.json pytorch_model.bin preprocessor_config.json --local-dir checkpoints/backbones/vit_b16
python -m applications.image_classification.prepare_synsigns
python -m applications.image_classification.prepare_gtsrb
python -m applications.image_classification.train_vit
```

### 5.2 Semantic segmentation

Place Cityscapes' `leftImg8bit/val` and `gtFine/val` under `data/raw/cityscapes/`. Place paired GTA5 PNGs at `data/raw/gta5/images/` and `labels_gt/`. The source loader expects masks encoded as the 19 Cityscapes train IDs, with 255 for ignored pixels.

```bash
huggingface-cli download nvidia/segformer-b2-finetuned-ade-512-512 config.json pytorch_model.bin preprocessor_config.json --local-dir checkpoints/backbones/segformer_b2
python -m applications.semantic_segmentation.prepare_cityscapes
python -m applications.semantic_segmentation.train_segformer
```

### 5.3 Object detection

Put `bdd100k_images_100k.zip` and an image-annotation archive containing the train and validation JSON files in `data/raw/bdd100k/`.

```bash
python -m applications.object_detection.prepare_bdd100k
python -m applications.object_detection.train_detector
```

### 5.4 Speech recognition

Extract LibriSpeech `train-clean-100` and `test-clean` into `data/raw/librispeech/`. Optional noise recordings can be set with `DA_NOISE_ROOT` and `CL_NOISE_ROOT`.

```bash
huggingface-cli download nvidia/stt_en_conformer_ctc_large stt_en_conformer_ctc_large.nemo --local-dir checkpoints/backbones/conformer_l
python -m applications.speech_recognition.prepare_librispeech
python -m applications.speech_recognition.train_conformer
```

### 5.5 Dialogue generation

Place the MultiWOZ 2.4 distribution at `data/raw/multiwoz_2_4/data/MULTIWOZ2.4.zip`.

```bash
huggingface-cli download TinyLlama/TinyLlama-1.1B-Chat-v1.0 --local-dir checkpoints/backbones/tinyllama_1_1b
python -m applications.dialogue_generation.prepare_multiwoz
python -m applications.dialogue_generation.train_adapter
```

### 5.6 Multimodal workloads

Prepare BDD100K as above. For CrisisMMD extract `CrisisMMD_v2.0/` and `crisismmd_datasplit_agreed_label/` under `data/raw/crisismmd/`.

```bash
huggingface-cli download dandelin/vilt-b32-mlm config.json preprocessor_config.json pytorch_model.bin tokenizer.json vocab.txt --local-dir checkpoints/backbones/vilt_b32
python -m applications.multimodal.prepare_driver_attention
python -m applications.multimodal.train_driver_attention
python -m applications.multimodal.profile_legacy_controller
python -m applications.multimodal.train_crisismmd
```

## 6 Experiments

### 6.1 Main workloads

Use `source-only` or `risk-controller` with any of the nine supported workloads. The predictive LLMPecker scheduler uses the same launcher for the five workloads below. Prepare each dataset and source checkpoint before running its experiment. [Supported workload names](#3-supported-models-and-datasets-in-different-applications)

```bash
for workload in image_classification_da image_classification_cl semantic_segmentation_da \
                speech_recognition_da speech_recognition_cl; do
  python scripts/run_experiment.py "$workload" llmpecker profile --smoke
  python scripts/run_experiment.py "$workload" llmpecker run --smoke
done
```

Omit `--smoke` from both commands for a standard replay. LLMPecker saves its predictors and block profiles in `checkpoints/llmpecker/`. Replay writes `results/<workload>/llmpecker/metrics.csv` with the inference metric, selected schedule, decision time, and retraining time for each replay tick. Use `python -m llmpecker.run --help` for stream, checkpoint, resource budget, and output options.

To evaluate a frozen source model with the LLMPecker replay's data split, set `--no-retraining` and a separate output directory.

```bash
python scripts/run_experiment.py image_classification_da llmpecker run --smoke \
  --no-retraining --output results/image_classification_da/frozen_replay
```

For the GTSRB DA comparison with PROCEED or DDG-DA, train the corresponding source adapter before starting replay.

```bash
python -m baselines.proceed.train_vit_adapter
python scripts/run_experiment.py image_classification_da proceed --smoke

python -m baselines.ddg_da.train_vit_adapter
python scripts/run_experiment.py image_classification_da ddg-da --smoke
```

### 6.2 Generalization across data modalities

The modality runner uses a two-layer classifier across all four modalities. It fits the feature scaler and source model on the source partition, then cycles through ordered target domains. In each target window it splits the samples into adaptation and evaluation subsets. [Modality runner](generalization/modalities/run.py)

| Modality | CLI entry | Dataset | Setting | Source → target domains | Metric |
| --- | --- | --- | --- | --- | --- |
| Temporal graph | `graph` | TGB tgbl-review v2 | CL | `early` → `mid`, `late`, `recent` | Binary link classification accuracy |
| Time series | `timeseries` | UCI Gas Sensor Array Drift | CL | Batch 1 → batches 2–3, 4–6, 7–8, and 9–10 | Gas-class accuracy |
| Tabular | `tabular` | ELEC2 | DA | Earliest chronological partition → four later partitions | Classification accuracy |
| Video | `video` | HMDB51 | DA | Clean clips → mild, moderate, and severe blur and noise | Action classification accuracy |

`source` keeps the source model fixed across the stream. `legacy-adapter` updates it with labeled target samples and replay in CL or with confidence-filtered pseudo-labels and source replay in DA. The graph loader uses one randomly sampled negative per observed edge. The HMDB51 loader computes color and intensity features from up to four frames per clip.

#### Prepare the modality datasets

The [download script](generalization/modalities/download_datasets.sh) accepts `all`, `graph`, `timeseries`, `tabular`, or `video`. It uses `curl` and `unzip`. HMDB51 extraction also uses `unrar`.

```bash
bash generalization/modalities/download_datasets.sh all

video_root=data/raw/generalization/modalities/hmdb51
mkdir -p "$video_root/class_archives" "$video_root/videos"
unrar x "$video_root/hmdb51_org.rar" "$video_root/class_archives/"
for archive in "$video_root"/class_archives/*.rar; do
  unrar x "$archive" "$video_root/videos/"
done
```

The runner expects these files under `data/raw/generalization/modalities/`.

| Entry | Expected input |
| --- | --- |
| `graph` | `tgbl-review_edgelist_v2.csv` anywhere under `tgb/` |
| `timeseries` | `gas_sensor_array_drift/batch1.dat` through `batch10.dat` |
| `tabular` | `elec2.csv`, including the `class` column |
| `video` | `hmdb51/videos/<class>/*.avi` |

Use `--data-root` to point the runner to an existing extraction. `LLMPECKER_MODALITY_DATA` changes the download directory.

#### Train and run the modality streams

Each `--stage all` command trains a source model and runs online evaluation. To reuse that checkpoint, run `--stage online` with the same modality, setting, method, and result root. `--stage pretrain` runs source training only.

```bash
for pair in graph:cl timeseries:cl tabular:da video:da; do
  for method in source legacy-adapter; do
    python -m generalization.modalities.run \
      --modality "${pair%:*}" --setting "${pair#*:}" \
      --method "$method" --stage all
  done
done
```

The defaults use 20 source-training epochs, five cycles, and two windows per target domain per cycle. The resulting run has 30 windows for graph and video and 40 for time series and tabular data. `--max-per-domain` controls subsampling before window construction. Graph negatives are generated after that subsampling, and the video loader samples by action class.

For a short check, use smaller samples and one cycle. A separate result root keeps standard-run outputs available.

```bash
python -m generalization.modalities.run \
  --modality graph --setting cl --method legacy-adapter --stage all \
  --epochs 2 --max-per-domain 300 --cycles 1 --windows-per-domain 1 \
  --device cpu --result-root results/smoke/modalities
```

Standard outputs appear in `results/generalization/modalities/<modality>/<setting>/<method>/`. `scenario.json` records the domain order and sample counts, `source_pretrained.pt` contains the source model and scaler, `round_metrics.csv` records accuracy before and after each update, and `summary.json` reports mean window accuracy.

### 6.3 Generalization across model architectures

All six classifiers use AG News with the same four labels. Source training uses clean text. Online DA cycles through `clean`, `word_mask`, `token_drop`, and `headline`. The target training subset supplies text for adaptation, and the target evaluation subset supplies labels for reporting accuracy. For each architecture, the earlier risk-based adapter and PROCEED use the same source checkpoint and stream sampling when their seed and window sizes match.

| Family | Model | `--architecture` | Input or initialization |
| --- | --- | --- | --- |
| CNN | TextCNN | `textcnn` | Word tokens and convolution widths 3, 4, and 5 |
| CNN | Char-CNN | `charcnn` | Character tokens and a stack of 1D convolutions |
| RNN | BiLSTM | `bilstm` | Word tokens and a two-layer bidirectional LSTM |
| RNN | BiGRU | `bigru` | Word tokens and a two-layer bidirectional GRU |
| Transformer | BERT-base | `bert` | `bert-base-uncased` checkpoint and tokenizer |
| Transformer | RoBERTa-base | `roberta` | `roberta-base` checkpoint and tokenizer |

#### Prepare AG News and source checkpoints

The runner populates `data/raw/generalization/ag_news/` on first use. Set `DA_AGNEWS_CACHE` to reuse an existing cache. The backbone downloader puts BERT and RoBERTa under `checkpoints/backbones/`. Set `DA_LOCAL_MODEL_ROOT` if the two backbone directories are already available elsewhere.

```bash
python -m generalization.architectures.download_backbones

for architecture in textcnn charcnn bilstm bigru bert roberta; do
  python -m generalization.architectures.pretrain_source --architecture "$architecture"
  python -m generalization.architectures.pretrain_proceed --architecture "$architecture"
done
```

`pretrain_source` defaults to 3 epochs, 120,000 training articles, and 7,600 evaluation articles. It writes `source_<architecture>_agnews.pt`. `pretrain_proceed` fits the comparison adapter from the source checkpoint and writes `proceed_<architecture>_agnews.pt`. Both use `checkpoints/generalization/architectures/` by default. Set `DA_SOURCE_CKPT` and `DA_PROCEED_CKPT` to load existing artifacts or `DA_SOURCE_CKPT_OUT` and `DA_PROCEED_CKPT_OUT` to change where training writes them.

#### Run the architecture comparison

The standard replay uses five cycles and two windows for each of the four target domains, for 40 windows per method and architecture. The default window samples are 512 adaptation articles and 512 evaluation articles. Set `DA_SEED`, `DA_NUM_CYCLES`, `DA_WINDOWS_PER_DOMAIN`, `DA_TRAIN_SAMPLES_PER_WINDOW`, and `DA_EVAL_SAMPLES_PER_WINDOW` consistently when comparing methods.

```bash
for architecture in textcnn charcnn bilstm bigru bert roberta; do
  python -m generalization.architectures.run_legacy_adapter --architecture "$architecture"
  python -m generalization.architectures.run_proceed --architecture "$architecture"
done
```

For a short online check with an existing TextCNN checkpoint, run one window per domain.

```bash
DA_NUM_CYCLES=1 DA_WINDOWS_PER_DOMAIN=1 DA_BATCH_SIZE=4 DA_NUM_WORKERS=0 \
DA_TRAIN_SAMPLES_PER_WINDOW=12 DA_EVAL_SAMPLES_PER_WINDOW=12 \
DA_SOURCE_REPLAY_SAMPLES=16 DA_CLEAR_GUARD_SAMPLES=16 \
DA_PROCEED_FB_STEPS=1 DA_PROCEED_CONCEPT_BATCHES=1 \
DA_RESULT_ROOT=results/smoke/architectures \
python -m generalization.architectures.run_proceed --architecture textcnn
```

Add `--source-only` to `run_legacy_adapter` to evaluate the frozen source model. The standard output directory is `results/generalization/architectures/<run-tag>/`. Set `DA_RESULT_ROOT` or `DA_TAG` to keep separate runs. Both methods write per-window target accuracy and rollback flags to `round_metrics.csv` and average window accuracy to `summary.json`.

### 6.4 Results

The figure reports the paper's inference metrics across nine workloads under the same resource budget. Each panel tracks performance over four hours and 20 evolving distributions.

<img src="fig/acc.png" alt="Paper results comparing inference performance over time under the same resource budget across nine workloads" width="100%">

## 7 Repository layout

```text
llmpecker/        Predictive retraining and block scheduling
applications/    Task adapters, data preparation, and source training
baselines/       Comparison methods grouped by name
generalization/  Data modality and model architecture experiments
scripts/         Workload launcher
fig/             Method and evaluation figures
tests/           Scheduler and manifest checks
```

Store datasets under `data/raw/`, prepared streams under `data/streams/`, and model weights and profiles under `checkpoints/`. The launcher resolves relative paths from the checkout root. To use an existing source checkpoint, set `DA_SOURCE_CKPT` or `CL_SOURCE_CKPT` for baseline runs and use `--checkpoint` for LLMPecker.

```bash
python -m unittest discover -s tests
```
