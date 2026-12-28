# Dairy-Cow-Multi-Task

End-to-end body condition monitoring of individual dairy cows via joint detection, scoring, and re-identification from RGB images

## 🔥 Overview

![Overview](Overview.png)

## 1️⃣ Data

The research dataset is not publicly available. The format below can be used with your own data.

`train.csv` lists the training images. The `test` command reads `test_gold.csv`, `reid_gallery.csv`, and `reid_query.csv`.

### 📁 Dataset Structure

```text
Dairy-Cow-Multi-Task-Dataset/
├── images/
│   ├── train/           # 85,242 images
│   ├── test_gold/       # 2,436 images
│   └── reid_query/      # 6,927 images
├── labels/
│   ├── train/           # 85,242 OBB label files
│   └── test_gold/       # 2,436 OBB label files
├── annotations/
│   └── manifest.csv
└── splits/
    ├── train.csv
    ├── test_gold.csv
    ├── reid_gallery.csv
    └── reid_query.csv
```

The manifest links the OBB, BCS, and ReID annotations. The ReID gallery reuses the 2,309 cow images in `test_gold/`, and each of those cows has three query images. Background images (164 in Train and 127 in Test) are used only for OBB detection.

`manifest.csv` uses `sample_key,image_path,label_path,cow_id,bcs_score,sequence_id,frame_index`. Paths are relative to the dataset root. Split files list `sample_key`, and `reid_query.csv` also has `query_number` (1–3). OBB labels use DOTA quadrilaterals. Background label files are empty.

## 2️⃣ Results

Results on the R5-14 test set, formed by merging the original validation and test splits. The 2,309 cow identities in this set are disjoint from the training identities. The same set was used for model selection.

| Method | OBB mAP50:95 (%) | BCS accuracy (%) | BCS macro-F1 (%) | BCS within ±0.25 (%) | ReID Rank-1 (%) | ReID mAP (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ours | 85.65 | 72.98 | 49.56 | 99.44 | 99.32 | 99.48 |

## 3️⃣ Code

The code includes CQIE and PAIL, single-GPU training, inference, and evaluation for OBB, BCS, and ReID.

### Setup

Use Python 3.10 or 3.11. Run these commands from the code directory to set up the CPU example.

```bash
python -m pip install torch==2.0.1+cpu torchvision==0.15.2+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install mmcv==2.0.1 -f https://download.openmmlab.com/mmcv/dist/cpu/torch2.0.0/index.html
python -m pip install -r requirements.txt
git clone https://github.com/wokaikaixinxin/O2-RT-DETR.git upstream
git -C upstream checkout e15b5a6696b864c50624ec8eed891785c8150c79
```

### Synthetic example

```bash
python examples/make_toy_data.py --out data/toy
python -m cow_mtl train --upstream upstream --data data/toy --random-init --epochs 1 --size 128 --workers 0 --out runs/toy
python -m cow_mtl infer --upstream upstream --checkpoint runs/toy/epoch_1.pth --image data/toy/images/test_gold/test_gold_toy_test_13_00.png --device cpu --size 128 --score 0 --out runs/toy/predictions.json
python -m cow_mtl test --upstream upstream --checkpoint runs/toy/epoch_1.pth --data data/toy --device cpu --size 128 --out runs/toy/metrics.json
```

The example checks training, inference, and evaluation on generated images. For your own data, follow the directory structure above and use the matching PyTorch and compiled MMCV builds for your CUDA version.
