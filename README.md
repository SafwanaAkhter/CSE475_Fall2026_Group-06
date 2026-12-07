# CSE475_Fall2026_Group-06

# CSE475 Fall2026 Group 06

**CSE475 — Machine Learning · Final Project: Transformer-Based Text Classification**
Department of Computer Science and Engineering, East West University, Dhaka
Instructor: Dr. Mohammad Rifat Ahmmad Rashid · Course section: `<add section>`

## 1. Group details — Group 06

| Student ID | Name | Main contribution |
|---|---|---|
| 2023-3-60-378 | Safwana Akhter |  (25%) |
| 2023-3-60-464 | Md. Shamim Patwary | (25%) |
| 2023-3-60-535 | Mashrur Hasan |  (25%) |
| 2023-2-60-091 | Md. Akil Hossain | (25%) |

## 2. Assigned dataset

| | |
|---|---|
| **Dataset** | BLUGE-NCC: Bangla News Classification — [`nahid-hub/BLUGE-bengali-news-classification`](https://huggingface.co/datasets/nahid-hub/BLUGE-bengali-news-classification) |
| **Task** | Supervised topic classification (7 classes: Business, Technology, Crime, Entertainment, International Affairs, Sports, Lifestyle) |
| **Language** | Bangla (Bangla script) |
| **Split** | Official split (train 49,840 / validation 6,230 / test 6,230), as allowed by the assignment. After removing duplicates and train/validation/test leakage: **49,538 / 6,160 / 6,137** |

## 3. Public Kaggle notebook

<https://www.kaggle.com/code/shamimpatwary/cse475-fall2026-group-06>

## 4. Results (held-out test set, 6,137 articles)

| Model | Hugging Face ID | Accuracy | Macro F1 | Training time |
|---|---|---|---|---|
| Model 1: mBERT | `bert-base-multilingual-cased` | 92.23% | 92.22% | 192.54 min |
| Model 2: BanglaBERT | `csebuetnlp/banglabert` | **94.79%** | **94.77%** | 182.83 min |

Both models exceed the 70% requirement for accuracy and macro F1. BanglaBERT is the better model (+2.56 points accuracy, +2.55 points macro F1). Hardware: Kaggle 2 × NVIDIA Tesla T4, FP16. Full precision/recall/F1 per class, confusion matrices, loss curves and error analysis are in the report.

---

## Setup used

- Seed 42; AdamW, learning rate 2e-5, 8 epochs, batch size 16 per GPU (32 effective), max length 256 tokens
- Dropout 0.2, weight decay 0.05, label smoothing 0.1; best checkpoint chosen by validation macro F1
- Preprocessing: Unicode NFC normalization, whitespace normalization, duplicate removal, leakage removal (training data never reduced by leakage removal)

## Repository structure

```
CSE475 Fall2026 Group 06/
├── README.md
├── notebooks/
│   └── CSE475 Fall2026 Group 06.ipynb      # same notebook as on Kaggle, with outputs
├── report/
│   ├── CSE475 Fall2026 Group 06 Report.pdf
│   └── source/                             # Word source of the report
├── results/                                # confusion matrices, loss curves, metrics tables (CSV/PNG)
└── requirements.txt
```

## Reproduce

1. Open the Kaggle notebook above (GPU enabled) and choose **Save Version → Save & Run All**.
2. Or run `notebooks/CSE475 Fall2026 Group 06.ipynb` locally after `pip install -r requirements.txt` (a GPU is strongly recommended; training took about 3 hours per model on 2 × T4).

Model checkpoints (> 100 MB) are not stored in this repository. The dataset is downloaded from the Hugging Face Hub at run time.
