#  Face Recognition System (PCA vs LDA)

A Jupyter Notebook assignment (*Introduction to Machine Learning — Assignment #3*) that builds a classical face-recognition pipeline on the **ORL/AT&T Faces dataset**, comparing **PCA** and **LDA** dimensionality reduction feeding into a **1-Nearest-Neighbor** classifier, plus a bonus face-vs-non-face binary classifier.

---

##  Project Structure

```
face-recognition-system-main/
├── Face_Recognition_Assignment3 (1).ipynb   # The full notebook (33 cells)
├── archive.zip                              # ORL/AT&T Faces dataset (40 subjects × 10 images, .pgm)
└── nonfaces dataset.zip                     # Non-face images for the bonus binary task (jpg)
```

---

##  What the Notebook Does

### Step 1–2: Load & Vectorize the Dataset
- Loads the **ORL/AT&T Database of Faces**: 40 subjects, 10 grayscale images each (92×112 px) → 400 images total.
- Each image is normalized to `[0,1]` and flattened into a 10,304-length vector.
- Stacked into a data matrix `D` of shape `(400, 10304)` with a label vector `y` (subject IDs 1–40).

### Step 3: Train/Test Split
- Odd-indexed images (0, 2, 4, …) → training set (200 samples, 5 per subject)
- Even-indexed images (1, 3, 5, …) → test set (200 samples, 5 per subject)

### Step 4: PCA Classification
- Runs PCA at four variance-retention levels: **α = 0.80, 0.85, 0.90, 0.95**
- Projects train/test data, fits a **1-NN classifier**, and reports accuracy + number of components kept for each α.
- Includes plots of accuracy vs. α and component count vs. α.
- **Finding:** higher α retains more variance and generally improves accuracy, with diminishing returns near α = 0.95.

### Step 5: LDA Classification
- Runs multiclass LDA with **39 components** (`n_classes − 1`).
- Fits 1-NN on the LDA-projected features and reports accuracy, plus a full confusion matrix.
- Compares best PCA accuracy vs. LDA accuracy in a bar chart — the notebook's takeaway is that **LDA (supervised) tends to outperform PCA (unsupervised)** for this classification task, since LDA explicitly maximizes between-class separability.

### Step 6: K-NN Tuning
- Sweeps **K = 1, 3, 5, 7** for both the best-PCA and LDA projections, plotting accuracy vs. K for each.
- **Finding:** K=1 tends to perform best, since every face class is fairly unique.

### Step 7: Bonus Work
- **7a — Face vs. Non-Face (binary) classification:** Combines all 400 face vectors with a real non-face image set (loaded from `nonfaces dataset.zip`, resized to 92×112 and flattened) and tests binary PCA (α=0.95) vs. binary LDA (1 dimension) 1-NN classifiers across varying non-face pool sizes (50 → 441 images). Includes a classification report and a visual grid of success/failure cases, plus a discussion of why accuracy alone is misleading under class imbalance (precision/recall/F1 recommended instead).
- **7b — Alternate train/test split (70/30):** Re-splits the face dataset into 7 training images / 3 test images per subject (instead of 50/50) and re-runs both PCA and LDA, comparing results in a grouped bar chart. **Finding:** more training data per class generally improves accuracy across all methods.

### Summary
The final cell recaps all results in a table and lists five key takeaways covering PCA vs. LDA trade-offs, the effect of K, the effect of more training data, and the imbalance caveat for the face/non-face binary task.

---



##  Dataset Details

| Dataset | Contents | Format |
|---|---|---|
| `archive.zip` (ORL/AT&T Faces) | 40 subjects (`s1`–`s40`), 10 images each | `.pgm`, 92×112 grayscale |
| `nonfaces dataset.zip` | Real-world non-face images (e.g. airplanes, and other object categories) used for the binary face/non-face bonus task | `.jpg`, various sizes (resized to 92×112 in the notebook) |

---

