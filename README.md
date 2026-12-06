<div align="center">

# CIFAR-10 Image Classification

### Custom CNN vs MobileNetV2 Transfer Learning

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat&logo=keras&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=flat&logo=googlecolab&logoColor=white)
<br/>

![Custom CNN Accuracy](https://img.shields.io/badge/Custom_CNN-80.28%25-blue?style=flat)
![MobileNetV2 Accuracy](https://img.shields.io/badge/MobileNetV2-89.13%25-success?style=flat)

![Dataset](https://img.shields.io/badge/Dataset-CIFAR--10-purple?style=flat)
![Images](https://img.shields.io/badge/Images-60K-lightgrey?style=flat)
![Classes](https://img.shields.io/badge/Classes-10-lightgrey?style=flat)

</div>

<br/>

**MobileNetV2 outperformed Custom CNN by 8.85 percentage points.**

</div>

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Problem Statement](#2-problem-statement)
3. [Project Objectives](#3-project-objectives)
4. [Dataset Description](#4-dataset-description)
5. [Tools and Technologies](#5-tools-and-technologies)
6. [Project Workflow](#6-project-workflow)
7. [Data Exploration and Preprocessing](#7-data-exploration-and-preprocessing)
8. [Model Development](#8-model-development)
9. [Training Configuration](#9-training-configuration)
10. [Model Evaluation](#10-model-evaluation)
11. [Training Performance](#11-training-performance)
12. [Confusion Matrix Analysis](#12-confusion-matrix-analysis)
13. [Inference and Sample Predictions](#13-inference-and-sample-predictions)
14. [Prediction Logs](#14-prediction-logs)
15. [Comparative Analysis](#15-comparative-analysis)
16. [Project Structure](#16-project-structure)
17. [Installation and Execution](#17-installation-and-execution)
18. [Key Findings](#18-key-findings)
19. [Conclusion](#19-conclusion)
20. [Future Enhancements](#20-future-enhancements)
21. [References](#21-references)

---

## 1. Introduction

Image classification is a fundamental computer vision task that enables machines to recognize and categorize objects present in digital images.

This project implements a complete image classification pipeline using the CIFAR-10 benchmark dataset. Two deep learning approaches are developed and compared:

- **Custom Convolutional Neural Network (CNN):** A neural network designed and trained from scratch.
- **MobileNetV2 Transfer Learning:** An ImageNet-pretrained convolutional neural network adapted to CIFAR-10 through transfer learning and fine-tuning.

The project covers dataset loading, exploration, preprocessing, normalization, data augmentation, model development, training, evaluation, visualization, and inference.

The primary objective is to investigate how transfer learning performs compared with a custom CNN trained from scratch.

## 2. Problem Statement

Classifying images accurately is challenging because objects belonging to different categories may share similar visual characteristics.

Variations in background, shape, orientation, color, and object appearance make image classification a challenging computer vision problem.

The objective is to develop deep learning models capable of classifying RGB images into ten categories and evaluate their performance using class-wise evaluation metrics and confusion matrices.

## 3. Project Objectives

- Load and explore a benchmark image dataset.
- Understand the distribution of images across different classes.
- Perform image preprocessing and pixel normalization.
- Divide the dataset into training, validation, and testing subsets.
- Apply data augmentation to improve model generalization.
- Design and train a custom CNN.
- Implement MobileNetV2 using pretrained ImageNet weights.
- Apply transfer learning and fine-tuning.
- Evaluate performance using accuracy, precision, recall, and F1-score.
- Generate confusion matrices for class-wise evaluation.
- Demonstrate inference using sample test images with predicted labels and confidence scores.
- Compare both models and identify the better-performing approach.

## 4. Dataset Description

### 4.1 Dataset Information

**Dataset:** CIFAR-10

CIFAR-10 is a benchmark image classification dataset containing 60,000 RGB images distributed across ten object categories.

Each image has a resolution of 32 × 32 pixels and belongs to one of ten classes.

| Property | Description |
|---|---|
| Dataset Name | CIFAR-10 |
| Total Images | 60,000 |
| Training Images | 50,000 |
| Testing Images | 10,000 |
| Image Dimensions | 32 × 32 pixels |
| Image Channels | 3 (RGB) |
| Number of Classes | 10 |
| Original Image Data Type | uint8 |
| Original Pixel Range | 0–255 |

### 4.2 Dataset Source

The original dataset is provided by the University of Toronto.

- [Official CIFAR-10 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
- [TensorFlow Keras CIFAR-10 API](https://www.tensorflow.org/api_docs/python/tf/keras/datasets/cifar10/load_data)
- [Original Dataset Paper](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf)

### 4.3 Dataset Loading

The dataset is loaded directly using the TensorFlow Keras built-in dataset API.

```python
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
```

The original training and testing partitions are preserved.

### 4.4 Dataset Classes

| Class ID | Class Name |
|---:|---|
| 0 | Airplane |
| 1 | Automobile |
| 2 | Bird |
| 3 | Cat |
| 4 | Deer |
| 5 | Dog |
| 6 | Frog |
| 7 | Horse |
| 8 | Ship |
| 9 | Truck |

### 4.5 Dataset Distribution

The original training dataset is divided using stratified sampling.

| Dataset Split | Number of Images | Images per Class |
|---|---:|---:|
| Training | 40,000 | 4,000 |
| Validation | 10,000 | 1,000 |
| Testing | 10,000 | 1,000 |
| **Total** | **60,000** | **6,000** |

The validation set is created from the original training set. The official test set is kept separate for final evaluation.

## 5. Tools and Technologies

| Technology | Application |
|---|---|
| Python | Programming and implementation |
| TensorFlow | Deep learning framework |
| Keras | Model development and training |
| NumPy | Numerical computations and image arrays |
| Pandas | Dataset handling and prediction logs |
| Matplotlib | Image and performance visualization |
| Seaborn | Confusion matrix visualization |
| Scikit-learn | Data splitting and evaluation metrics |
| Google Colab | Notebook execution and GPU training |

## 6. Project Workflow

```text
                   CIFAR-10 DATASET
                         |
                         v
                  DATASET LOADING
                         |
                         v
                 DATASET EXPLORATION
                         |
                         v
                IMAGE PREPROCESSING
                         |
                         v
           NORMALIZATION AND AUGMENTATION
                         |
                         v
         TRAIN / VALIDATION / TEST PARTITION
                         |
                 +-------+-------+
                 |               |
                 v               v
              CUSTOM CNN     MOBILENETV2
                 |          TRANSFER LEARNING
                 v               |
            MODEL TRAINING        v
                              FINE-TUNING
                 |               |
                 +-------+-------+
                         |
                         v
                   MODEL EVALUATION
                         |
              +----------+----------+
              |          |          |
              v          v          v
            METRICS   CONFUSION  INFERENCE
                       MATRIX      DEMO
              |          |          |
              +----------+----------+
                         |
                         v
                  MODEL COMPARISON
                         |
                         v
                   EXPORT RESULTS
```

## 7. Data Exploration and Preprocessing

### 7.1 Dataset Exploration

The following properties are examined:

- Training and testing image shapes.
- Label shapes and data types.
- Minimum and maximum pixel values.
- Number of images in each class.
- Class distribution.
- Sample images from all ten categories.

### 7.2 Label Preparation

The original labels are reshaped into one-dimensional arrays to support sparse categorical classification.

### 7.3 Custom CNN Normalization

The original image pixel values range from 0 to 255.

The images are converted to `float32` and normalized to the range 0 to 1.

**Normalization Formula:**

\[
x_{\text{normalized}} = \frac{x}{255.0}
\]

```python
x_train_normalized = x_train.astype("float32") / 255.0
x_test_normalized = x_test.astype("float32") / 255.0
```

### 7.4 Training and Validation Split

The original training dataset is divided using:

- Training proportion: 80%.
- Validation proportion: 20%.
- Random state: 42.
- Stratified sampling to preserve class distribution.

The official test dataset remains separate and is used for final evaluation.

### 7.5 Data Augmentation

Data augmentation is incorporated into the Custom CNN architecture.

The following transformations are applied:

- Random horizontal flipping.
- Random rotation.
- Random translation.
- Random zoom.

These transformations help the model learn more robust visual features.

### 7.6 MobileNetV2 Preprocessing

MobileNetV2 requires a different input preparation pipeline.

- Images are resized from 32 × 32 to 96 × 96 pixels.
- MobileNetV2-specific `preprocess_input()` is applied.
- Input values are transformed according to the pretrained architecture's expected input range.

The MobileNetV2 pipeline uses the correctly separated 40,000 training images and 10,000 validation images.

## 8. Model Development

### 8.1 Model 1 – Custom CNN

A custom convolutional neural network is developed and trained from scratch.

#### Architecture

| Layer / Component | Configuration |
|---|---|
| Input | 32 × 32 × 3 |
| Data Augmentation | Flip, Rotation, Translation, Zoom |
| Convolutional Block 1 | 2 Conv2D layers, 32 filters |
| Convolutional Block 2 | 2 Conv2D layers, 64 filters |
| Convolutional Block 3 | 2 Conv2D layers, 128 filters |
| Kernel Size | 3 × 3 |
| Activation | ReLU |
| Normalization | Batch Normalization |
| Pooling | Max Pooling |
| Regularization | Dropout |
| Feature Aggregation | Global Average Pooling |
| Dense Layer | 128 neurons |
| Output Layer | 10 neurons |
| Output Activation | Softmax |

**Total Parameters:** 306,154

#### Architecture Design Choices

- Convolutional layers extract spatial features from images.
- Batch Normalization helps stabilize training.
- ReLU introduces non-linearity.
- Max Pooling reduces spatial dimensions.
- Dropout helps reduce overfitting.
- Global Average Pooling reduces the number of parameters before classification.
- Softmax produces class probabilities for the ten categories.

### 8.2 Model 2 – MobileNetV2 Transfer Learning

MobileNetV2 is a lightweight convolutional neural network pretrained on ImageNet.

Instead of learning all visual features from the beginning, the model reuses pretrained feature representations and adapts them to the CIFAR-10 classification task.

#### Architecture

| Layer / Component | Configuration |
|---|---|
| Base Model | MobileNetV2 |
| Pretrained Weights | ImageNet |
| Input Size | 96 × 96 × 3 |
| Initial Base Model | Frozen |
| Feature Aggregation | Global Average Pooling |
| Normalization | Batch Normalization |
| Regularization | Dropout |
| Dense Layer | 128 neurons |
| Output Layer | 10 neurons |
| Output Activation | Softmax |

**Total Parameters:** 2,428,362

**Trainable Parameters during Initial Training:** 167,818

#### Transfer Learning Strategy

**Phase 1 – Feature Extraction**

1. Load MobileNetV2 with pretrained ImageNet weights.
2. Exclude the original classification head.
3. Freeze the pretrained base model.
4. Add a custom classification head for ten CIFAR-10 classes.
5. Train the newly added classification layers.

**Phase 2 – Fine-Tuning**

1. Unfreeze selected layers of the MobileNetV2 base model.
2. Keep Batch Normalization layers frozen.
3. Use a lower learning rate of 0.00001.
4. Continue training to adapt pretrained features to CIFAR-10.

This two-phase strategy allows the model to retain useful pretrained features while adapting them to the target dataset.

## 9. Training Configuration

### 9.1 Custom CNN Hyperparameters

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 64 |
| Maximum Epochs | 50 |
| Loss Function | Sparse Categorical Crossentropy |
| Early Stopping Patience | 8 |
| Learning Rate Reduction Factor | 0.5 |
| Minimum Learning Rate | 0.000001 |

**Training Callbacks**

- EarlyStopping – monitors validation loss and restores the best weights.
- ReduceLROnPlateau – reduces learning rate when validation loss stops improving.
- ModelCheckpoint – saves the best model based on validation loss.

### 9.2 MobileNetV2 Hyperparameters

| Hyperparameter | Initial Training | Fine-Tuning |
|---|---:|---:|
| Optimizer | Adam | Adam |
| Learning Rate | 0.001 | 0.00001 |
| Batch Size | 64 | 64 |
| Maximum Epochs | 20 | 10 |
| Base Model | Frozen | Selected layers unfrozen |
| Batch Normalization | Frozen | Frozen |

**Training Callbacks**

- EarlyStopping.
- ReduceLROnPlateau.
- ModelCheckpoint.

## 10. Model Evaluation

Both models are evaluated using the official CIFAR-10 test dataset containing 10,000 images.

The following metrics are used:

| Metric | Purpose |
|---|---|
| Accuracy | Overall proportion of correctly classified images |
| Precision | Correct positive predictions among all positive predictions |
| Recall | Correctly identified actual instances |
| F1-Score | Harmonic mean of precision and recall |
| Confusion Matrix | Class-wise comparison of actual and predicted labels |
| Test Loss | Measures prediction error using the classification loss function |

### 10.1 Custom CNN Classification Report

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Airplane | 84.60% | 79.10% | 81.76% |
| Automobile | 91.41% | 91.50% | 91.45% |
| Bird | 79.32% | 72.10% | 75.54% |
| Cat | 74.10% | 53.50% | 62.14% |
| Deer | 79.11% | 80.30% | 79.70% |
| Dog | 82.96% | 62.30% | 71.16% |
| Frog | 64.18% | 94.80% | 76.54% |
| Horse | 87.09% | 85.00% | 86.03% |
| Ship | 85.22% | 91.10% | 88.06% |
| Truck | 81.31% | 93.10% | 86.81% |
| **Macro Average** | **80.93%** | **80.28%** | **79.92%** |
| **Weighted Average** | **80.93%** | **80.28%** | **79.92%** |

### 10.2 MobileNetV2 Classification Report

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Airplane | 90.45% | 90.00% | 90.23% |
| Automobile | 94.68% | 94.40% | 94.54% |
| Bird | 89.54% | 87.30% | 88.41% |
| Cat | 78.85% | 78.30% | 78.58% |
| Deer | 83.27% | 90.10% | 86.55% |
| Dog | 84.59% | 81.80% | 83.17% |
| Frog | 92.06% | 92.70% | 92.38% |
| Horse | 91.36% | 90.90% | 91.13% |
| Ship | 93.41% | 93.50% | 93.45% |
| Truck | 93.42% | 92.30% | 92.86% |
| **Macro Average** | **89.16%** | **89.13%** | **89.13%** |
| **Weighted Average** | **89.16%** | **89.13%** | **89.13%** |

## 11. Training Performance

Training and validation curves are generated to understand how the models learn over multiple epochs.

### 11.1 Custom CNN

**Training vs Validation Accuracy**

![Custom CNN Accuracy Curve](results/visualizations/cnn_accuracy_curve.png)

**Training vs Validation Loss**

![Custom CNN Loss Curve](results/visualizations/cnn_loss_curve.png)

### 11.2 MobileNetV2

**Training vs Validation Accuracy**

![MobileNetV2 Accuracy Curve](results/visualizations/mobilenetv2_accuracy_curve.png)

**Training vs Validation Loss**

![MobileNetV2 Loss Curve](results/visualizations/mobilenetv2_loss_curve.png)

## 12. Confusion Matrix Analysis

Confusion matrices are generated for both models to evaluate classification performance across individual classes.

### 12.1 Custom CNN Confusion Matrix

![Custom CNN Confusion Matrix](results/visualizations/cnn_confusion_matrix.png)

### 12.2 MobileNetV2 Confusion Matrix

![MobileNetV2 Confusion Matrix](results/visualizations/mobilenetv2_confusion_matrix.png)

## 13. Inference and Sample Predictions

An inference demonstration is included to show how both trained models classify previously unseen test images.

For each sample image, the visualization displays:

- Actual class label.
- Predicted class label.
- Prediction confidence percentage.
- Correct or incorrect classification status.

### 13.1 Custom CNN – Sample Predictions

![Custom CNN Sample Predictions](results/visualizations/cnn_sample_predictions.png)

### 13.2 MobileNetV2 – Sample Predictions

![MobileNetV2 Sample Predictions](results/visualizations/mobilenetv2_sample_predictions.png)

Both models use the same selected test-image indices for this demonstration.

Prediction confidence represents the model's estimated probability for its predicted class. A high confidence score does not guarantee that the prediction is correct.

## 14. Prediction Logs

Prediction results are exported as CSV files for further inspection and analysis.

Both models generate predictions for all 10,000 official test images.

### 14.1 Prediction Log Structure

| Column | Description |
|---|---|
| Image_Index | Index of the test image |
| Actual_Label | Ground-truth class |
| Predicted_Label | Model-predicted class |
| Confidence | Predicted class probability |
| Correct | Whether the prediction matches the actual label |

### 14.2 Exported Files

| File | Records |
|---|---:|
| `cnn_prediction_logs.csv` | 10,000 |
| `mobilenetv2_prediction_logs.csv` | 10,000 |

**Storage Location:**

```text
results/
└── predictions/
    ├── cnn_prediction_logs.csv
    └── mobilenetv2_prediction_logs.csv
```

These logs provide a record of every test prediction, including incorrect classifications and their confidence scores.

## 15. Comparative Analysis

### 15.1 Overall Model Comparison

Both models are compared using their official test-set results.

| Evaluation Metric | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Test Accuracy | 80.28% | **89.13%** |
| Test Loss | 0.5898 | **0.3360** |
| Macro F1-Score | 79.92% | **89.13%** |
| Weighted F1-Score | 79.92% | **89.13%** |

### 15.2 Performance Visualization

![Custom CNN vs MobileNetV2](results/visualizations/model_performance_comparison.png)

### 15.3 Comparative Findings

- MobileNetV2 achieved 89.13% test accuracy, compared with 80.28% for the Custom CNN.
- The accuracy improvement was 8.85 percentage points.
- MobileNetV2 achieved a lower test loss.
- MobileNetV2 achieved a higher macro F1-score, indicating stronger performance across the ten classes.
- The pretrained architecture performed better overall on the CIFAR-10 test set.
- Both models still experienced errors when distinguishing visually similar animal classes.

**Overall Result:** MobileNetV2 achieved better performance than the Custom CNN on the CIFAR-10 test dataset.

The model comparison values are also available in:

`results/model_comparison.csv`

## 16. Project Structure

```text
CIFAR10-Image-Classification/
│
├── notebooks/
│   └── Image_classification_CIFAR10.ipynb
│
├── models/
│   ├── final_custom_cnn.keras
│   └── final_mobilenetv2.keras
│
├── results/
│   │
│   ├── visualizations/
│   │   ├── cnn_accuracy_curve.png
│   │   ├── cnn_loss_curve.png
│   │   ├── cnn_confusion_matrix.png
│   │   ├── cnn_sample_predictions.png
│   │   ├── mobilenetv2_accuracy_curve.png
│   │   ├── mobilenetv2_loss_curve.png
│   │   ├── mobilenetv2_confusion_matrix.png
│   │   ├── mobilenetv2_sample_predictions.png
│   │   └── model_performance_comparison.png
│   │
│   ├── predictions/
│   │   ├── cnn_prediction_logs.csv
│   │   └── mobilenetv2_prediction_logs.csv
│   │
│   └── model_comparison.csv
│
├── README.md
└── requirements.txt
```

## 17. Installation and Execution

### 17.1 Prerequisites

- Python 3.9 or later.
- pip package manager.
- Jupyter Notebook or Google Colab.
- GPU recommended for faster training.

### 17.2 Clone the Repository

```bash
git clone https://github.com/Harshiii3110/CIFAR10-Image-Classification.git

cd CIFAR10-Image-Classification
```

### 17.3 Install Dependencies

```bash
pip install -r requirements.txt
```

### 17.4 Open the Notebook

Open the following notebook:

```text
notebooks/Image_classification_CIFAR10.ipynb
```

The notebook can be executed using Google Colab or Jupyter Notebook.

### 17.5 Execute the Notebook

Run the cells sequentially to reproduce the complete workflow:

1. Environment setup.
2. Dataset loading and exploration.
3. Data preprocessing and augmentation.
4. Custom CNN development and training.
5. MobileNetV2 transfer learning and fine-tuning.
6. Model evaluation.
7. Confusion matrix generation.
8. Sample image inference.
9. Performance comparison.
10. Exporting models and results.

The dataset is downloaded through the TensorFlow Keras dataset API.

### 17.6 Reuse the Saved Models

The trained models are available in the `models/` directory.

```python
import tensorflow as tf

# Load the trained Custom CNN
cnn_model = tf.keras.models.load_model(
    "models/final_custom_cnn.keras"
)

# Load the trained MobileNetV2
mobilenet_model = tf.keras.models.load_model(
    "models/final_mobilenetv2.keras"
)
```

The complete notebook retrains the models when executed from the beginning. Loading the saved models allows inference without repeating the training process.

## 18. Key Findings

1. A custom CNN can learn useful visual features directly from the target dataset.
2. Transfer learning provides a strong starting point by reusing pretrained visual representations.
3. Fine-tuning selected pretrained layers can improve classification performance.
4. Accuracy alone does not explain class-wise model behavior; precision, recall, F1-score, and confusion matrices provide additional insight.
5. Visually similar categories remain challenging for image classification.
6. Prediction confidence is useful for understanding model outputs but should not be treated as a guarantee of correctness.
7. Evaluating both models on the same held-out test set enables a fair performance comparison.

## 19. Conclusion

This project implements a complete image classification pipeline using the CIFAR-10 benchmark dataset and compares two deep learning approaches: a Custom CNN trained from scratch and MobileNetV2 using transfer learning.

Both models undergo preprocessing, training, evaluation, and inference. Their performance is analyzed using classification reports, confusion matrices, training curves, sample predictions, and prediction logs.

MobileNetV2 achieved the better overall result, with 89.13% test accuracy and an 89.13% macro F1-score, outperforming the Custom CNN.

The project demonstrates the practical application of convolutional neural networks, transfer learning, fine-tuning, image preprocessing, and model evaluation in computer vision.

## 20. Future Enhancements

- Experiment with additional pretrained architectures such as ResNet and EfficientNet.
- Explore advanced image augmentation techniques.
- Perform systematic hyperparameter optimization.
- Improve classification performance for visually similar categories.
- Implement an interactive image classification application.
- Explore model compression and inference optimization.

## 21. References

1. Krizhevsky, A., Nair, V., and Hinton, G. **CIFAR-10 and CIFAR-100 Datasets.** University of Toronto.  
   https://www.cs.toronto.edu/~kriz/cifar.html

2. Krizhevsky, A. (2009). **Learning Multiple Layers of Features from Tiny Images.**  
   https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf

3. TensorFlow. **CIFAR-10 Dataset Loading API.**  
   https://www.tensorflow.org/api_docs/python/tf/keras/datasets/cifar10/load_data

4. TensorFlow. **MobileNetV2 Documentation.**  
   https://www.tensorflow.org/api_docs/python/tf/keras/applications/MobileNetV2

5. TensorFlow. **MobileNetV2 Preprocessing Documentation.**  
   https://www.tensorflow.org/api_docs/python/tf/keras/applications/mobilenet_v2/preprocess_input

---

<div align="center">

**CIFAR-10 Image Classification**

*Computer Vision | Deep Learning | Transfer Learning*

</div>
