# CIFAR-10 Image Classification with Convolutional Neural Networks

A Keras-based image classification project using **Convolutional Neural Networks (CNNs)** to classify CIFAR-10 images into 10 categories. The project compares a baseline CNN with an improved residual CNN system and selects the final configuration using a held-out validation set.

<p align="center">
  <img src="assets/cifar10_samples.png" alt="Examples from the CIFAR-10 training dataset" width="85%">
</p>

## Results

The selected model is an ensemble of two independently trained residual CNNs, combined with horizontal-flip test-time augmentation.

| Model | Validation Accuracy | Macro Precision | Macro Recall | Macro F1-score | Official Test Accuracy |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 67.12% | 68.75% | 67.12% | 67.21% | — |
| **Selected residual CNN ensemble** | **96.44%** | **96.44%** | **96.44%** | **96.44%** | **96.17%** |

- **Validation set:** 5,000 images
- **Official test set:** 10,000 images
- **Final ensemble parameters:** 22,367,124
- **Saved model size:** approximately 90.0 MB (`model.keras`)

> The 96.17% score is measured on the official CIFAR-10 test set. The instructor's separate hidden-image score is not available in this notebook and should not be inferred from the official test result.

## Dataset and preprocessing

The project uses the CIFAR-10 dataset, which contains 60,000 RGB images of size `32 × 32 × 3` across the following classes:

`airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`.

The official dataset contains 50,000 training images and 10,000 test images. The training portion was split into 45,000 training images and 5,000 validation images using a **stratified 90/10 split** with random seed `42`. Each class has 500 images in the validation set.

Pixel values were converted to `float32` and normalized from `[0, 255]` to `[0, 1]`.

## Model architectures

### Baseline CNN

The baseline model is a CNN built from scratch using Keras:

- Input shape: `32 × 32 × 3`
- `Conv2D(32)` followed by `MaxPooling2D`
- `Conv2D(64)` followed by `MaxPooling2D`
- `Flatten`
- `Dense(128)`
- 10-class softmax output

It contains **545,098 parameters** and was trained for 15 epochs using Adam with a learning rate of `0.001` and a batch size of `64`.

### Improved residual CNN system

The improved model uses a 64-filter convolutional stem followed by eight residual blocks with filter sizes:

`64 → 64 → 128 → 128 → 256 → 256 → 512 → 512`

The network uses global average pooling, dropout (`0.1`) and a 10-class softmax output. Each residual network contains **11,183,562 parameters**. The final system combines two independently trained networks and averages predictions across the original and horizontally flipped input images.

## Training and regularization

The improved configuration used the following techniques:

- Mixed-precision training
- SGD optimizer with momentum `0.9` and Nesterov momentum
- Weight decay of `5 × 10⁻⁴`
- Warm-up and cosine learning-rate schedule, with 5 warm-up epochs and peak learning rate `0.1`
- Random translations of up to 4 pixels
- Random horizontal flips
- CutMix augmentation with probability `0.5`
- Label smoothing of `0.1`
- Dropout of `0.1`
- Early stopping with patience of 60 epochs

Each residual network was trained for up to 200 epochs with a batch size of `128`. Model selection was based on validation accuracy. The ensemble with horizontal-flip test-time augmentation achieved the best validation result among the evaluated configurations.

## Training curves

The plots compare the baseline CNN and the first improved residual network.

<p align="center">
  <img src="assets/training_curves.png" alt="Baseline and improved residual CNN training and validation accuracy and loss curves" width="100%">
</p>

The baseline reached **91.28% training accuracy** but only **67.12% final validation accuracy**. Its validation accuracy peaked at 69.34% around epoch 7 and then declined, while validation loss increased to 1.6198, indicating overfitting.

The improved model achieved much stronger validation performance. Its training accuracy is measured on augmented/CutMix batches, so it is not directly comparable to the baseline training accuracy.

## Validation evaluation

### Confusion matrix

The following confusion matrix shows the selected ensemble's predictions on all 5,000 validation images. Rows represent true labels and columns represent predicted labels.

<p align="center">
  <img src="assets/confusion_matrix.png" alt="Confusion matrix for the selected ensemble on the CIFAR-10 validation set" width="85%">
</p>

The selected model correctly classified **4,822 out of 5,000 validation images**. The largest individual confusions were:

| True class | Predicted class | Incorrect predictions |
|---|---|---:|
| Cat | Dog | 17 |
| Dog | Cat | 15 |
| Truck | Automobile | 10 |
| Automobile | Truck | 8 |
| Bird | Airplane | 8 |
| Bird | Cat | 7 |

### Per-class validation metrics

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Airplane | 97.39% | 97.00% | 97.19% | 500 |
| Automobile | 97.41% | 97.80% | 97.60% | 500 |
| Bird | 96.49% | 93.40% | 94.92% | 500 |
| Cat | 93.03% | 93.40% | 93.21% | 500 |
| Deer | 96.22% | 96.60% | 96.41% | 500 |
| Dog | 94.60% | 94.60% | 94.60% | 500 |
| Frog | 96.66% | 98.40% | 97.52% | 500 |
| Horse | 96.81% | 97.20% | 97.01% | 500 |
| Ship | 98.02% | 98.80% | 98.41% | 500 |
| Truck | 97.79% | 97.20% | 97.49% | 500 |

Ship achieved the highest F1-score (**98.41%**), while cat had the lowest (**93.21%**). Cat/dog and truck/automobile similarities account for several of the remaining classification errors.

### Example predictions

The figure below contains 12 validation examples selected in the notebook: six correct predictions (green) and six incorrect predictions (red).

<p align="center">
  <img src="assets/validation_predictions.png" alt="Correct and incorrect validation predictions" width="100%">
</p>

## Conclusion

The improved residual CNN system substantially outperformed the baseline CNN. Residual connections, data augmentation, CutMix, label smoothing, learning-rate scheduling and ensembling helped improve generalization. The selected system achieved **96.44% validation accuracy** and **96.17% official test accuracy**.

## Technologies

- Python
- TensorFlow and Keras
- NumPy and Pandas
- Scikit-learn
- Matplotlib and Seaborn

## Running the notebook

Install the notebook dependencies:

```bash
python -m pip install "tensorflow[and-cuda]" scikit-learn seaborn pandas pillow matplotlib ipykernel
```

Then open and run `AI-LAB-3.ipynb` in Jupyter Notebook or JupyterLab. The notebook loads CIFAR-10 through `keras.datasets.cifar10` and performs preprocessing, training and evaluation.

## Generated files

The notebook saves the final Keras model as `model.keras` and the class-index mapping as `class_labels.json`.

**Submission note:** The supplied notebook saves these two artifacts, but does not show a separate standalone prediction script/function for an arbitrary `32 × 32` RGB image. Add that script separately if it is required for the submission.
