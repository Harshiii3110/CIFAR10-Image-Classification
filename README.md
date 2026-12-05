 <div align="center">

# CIFAR-10 Image Classification Using Deep Learning

### Custom CNN vs MobileNetV2 Transfer Learning

**A Comparative Study of Deep Learning Approaches for Multi-Class Image Classification**

<br/>

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square&logo=python&logoColor=white)

<br/>

**89.36% Test Accuracy**

**60,000 Images | 10 Classes | 2 Deep Learning Models**

</div>

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Problem Statement](#2-problem-statement)
3. [Project Objectives](#3-project-objectives)
4. [Dataset Description and Source](#4-dataset-description-and-source)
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
18. [Key Observations](#18-key-observations)
19. [Conclusion](#19-conclusion)
20. [Future Enhancements](#20-future-enhancements)
21. [References](#21-references)

---

## 1. Introduction

Image classification is a fundamental task in computer vision that enables machines to recognize and categorize objects present in digital images.

This project implements a complete image classification pipeline using the CIFAR-10 benchmark dataset. Two deep learning approaches are developed and compared:

- **Custom Convolutional Neural Network (CNN):** A neural network designed and trained from scratch.
- **MobileNetV2 Transfer Learning:** An ImageNet-pretrained convolutional neural network adapted to CIFAR-10 through transfer learning and fine-tuning.

The project covers the complete workflow, including dataset loading, exploration, preprocessing, normalization, data augmentation, model development, training, evaluation, visualization, and inference.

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

## 4. Dataset Description and Source

### 4.1 Dataset Information

**Dataset:** CIFAR-10

CIFAR-10 is a benchmark image classification dataset containing 60,000 RGB images distributed across ten mutually exclusive object categories.

The dataset was created by **Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton** as a labeled subset of the 80 Million Tiny Images dataset.

Each image has a resolution of 32 × 32 pixels and belongs to one of ten classes.

### 4.2 Original Dataset Source

The original dataset is provided by the University of Toronto.

- **Official Dataset Website:** [CIFAR-10 and CIFAR-100 Datasets](https://www.cs.toronto.edu/~kriz/cifar.html)
- **Dataset Documentation:** [TensorFlow Keras CIFAR-10 API](https://www.tensorflow.org/api_docs/python/tf/keras/datasets/cifar10/load_data)
- **Original Dataset Paper:** [Learning Multiple Layers of Features from Tiny Images](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf)

### 4.3 Dataset Loading Method

The dataset is loaded directly using the TensorFlow Keras built-in dataset API.

```python
# Load CIFAR-10 dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
```

This method automatically downloads and loads the original training and testing arrays.

The dataset is not manually split from a downloaded image folder. The original CIFAR-10 training and testing partitions are preserved.

### 4.4 Dataset Specifications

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

### 4.5 Dataset Classes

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

### 4.6 Dataset Distribution

The original CIFAR-10 training dataset contains 50,000 images, with 5,000 images per class. The official test dataset contains 10,000 images, with 1,000 images per class.

The original training dataset is further divided using stratified sampling.

| Dataset Split | Number of Images | Images per Class |
|---|---:|---:|
| Training | 40,000 | 4,000 |
| Validation | 10,000 | 1,000 |
| Testing | 10,000 | 1,000 |
| **Total** | **60,000** | **6,000** |

The validation set is created from the original training set. The official test set is kept separate for final evaluation.

### 4.7 Dataset Distribution Visualization

The class distribution is explored using a bar chart to verify that all ten categories are represented equally.

---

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

All libraries and tools used are open-source.

## 6. Project Workflow

The project follows a complete image classification pipeline.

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
                +--------+--------+
                |                 |
                v                 v
             CUSTOM CNN        MOBILENETV2
                |             TRANSFER LEARNING
                |                 |
                v                 v
           MODEL TRAINING      FINE-TUNING
                |                 |
                +--------+--------+
                         |
                         v
                  MODEL EVALUATION
                         |
             +-----------+-----------+
             |           |           |
             v           v           v
          METRICS    CONFUSION    INFERENCE
                      MATRIX        DEMO
             |           |           |
             +-----------+-----------+
                         |
                         v
                 MODEL COMPARISON
                         |
                         v
                  EXPORT RESULTS
```

## 7. Data Exploration and Preprocessing

Preprocessing is performed separately for the two model architectures because they require different input formats.

### 7.1 Dataset Exploration

The following properties are examined:

- Training and testing image shapes.
- Label shapes and data types.
- Minimum and maximum pixel values.
- Number of images in each class.
- Class distribution.
- Sample images from all ten categories.

The exploration confirms that the dataset contains 50,000 training images and 10,000 testing images, with RGB image dimensions of 32 × 32.

### 7.2 Label Preparation

The original labels are reshaped into one-dimensional arrays to support sparse categorical classification.

### 7.3 Custom CNN Normalization

The original image pixel values range from 0 to 255.

The images are converted to `float32` and normalized to the range 0 to 1.

**Normalization Formula:**

```text
Normalized Pixel Value = Original Pixel Value / 255.0
```

**Python Implementation:**

```python
# Normalize image pixel values
x_train_normalized = x_train.astype("float32") / 255.0
x_test_normalized = x_test.astype("float32") / 255.0
```

This scaling ensures that pixel values fall within a consistent range, helping the model train effectively.

### 7.4 Training and Validation Split

The original training dataset is divided using:

- Training proportion: 80%.
- Validation proportion: 20%.
- Random state: 42.
- Stratified sampling to preserve class distribution.

The official test dataset remains separate and is used for final evaluation.

### 7.5 Data Augmentation

Data augmentation is incorporated into the Custom CNN architecture to introduce variations in the training images.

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

---

## 8. Model Development

Two different deep learning approaches are implemented to compare learning from scratch with pretrained feature extraction.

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

---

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

The model stopped at epoch 37 through early stopping, and the best weights were restored from epoch 29.

**Best Validation Accuracy:** 80.73%

### 9.2 MobileNetV2 Hyperparameters

| Hyperparameter | Initial Training | Fine-Tuning |
|---|---:|---:|
| Optimizer | Adam | Adam |
| Learning Rate | 0.001 | 0.00001 |
| Batch Size | 64 | 64 |
| Epochs | 20 | 10 |
| Base Model | Frozen | Selected layers unfrozen |
| Batch Normalization | Frozen | Frozen |

**Training Callbacks**

- EarlyStopping.
- ReduceLROnPlateau.
- ModelCheckpoint.

**Best Validation Accuracy after Fine-Tuning:** 89.55%

---

## 10. Model Evaluation

Both models are evaluated using the official CIFAR-10 test dataset containing 10,000 images.

The following metrics are used.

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
| Airplane | 82.15% | 84.70% | 83.41% |
| Automobile | 90.91% | 93.00% | 91.94% |
| Bird | 86.99% | 59.50% | 70.67% |
| Cat | 74.33% | 58.20% | 65.28% |
| Deer | 85.73% | 65.50% | 74.26% |
| Dog | 73.79% | 74.90% | 74.34% |
| Frog | 58.61% | 96.00% | 72.78% |
| Horse | 84.32% | 87.10% | 85.69% |
| Ship | 92.94% | 86.90% | 89.82% |
| Truck | 84.00% | 91.90% | 87.77% |
| **Macro Average** | **81.38%** | **79.77%** | **79.60%** |

### 10.2 MobileNetV2 Classification Report

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Airplane | 89.02% | 90.80% | 89.90% |
| Automobile | 96.71% | 94.20% | 95.44% |
| Bird | 90.73% | 86.10% | 88.35% |
| Cat | 82.51% | 75.00% | 78.58% |
| Deer | 84.11% | 88.90% | 86.44% |
| Dog | 84.23% | 82.80% | 83.51% |
| Frog | 88.87% | 94.20% | 91.46% |
| Horse | 91.85% | 91.30% | 91.57% |
| Ship | 92.03% | 95.80% | 93.88% |
| Truck | 93.29% | 94.50% | 93.89% |
| **Macro Average** | **89.33%** | **89.36%** | **89.30%** |

---

## 11. Training Performance

Training and validation curves are generated to understand how the models learn over multiple epochs.

### 11.1 Custom CNN

**Training vs Validation Accuracy**

![Custom CNN Accuracy Curve](results/visualizations/cnn_accuracy_curve.png)

**Training vs Validation Loss**

![Custom CNN Loss Curve](results/visualizations/cnn_loss_curve.png)

**Observations**

- Training accuracy improved throughout the training process.
- Best validation accuracy reached 80.73%.
- Training loss decreased consistently.
- Validation loss fluctuated during training.
- Early stopping restored the best validation weights.

### 11.2 MobileNetV2

**Training vs Validation Accuracy**

![MobileNetV2 Accuracy Curve](results/visualizations/mobilenetv2_accuracy_curve.png)

**Training vs Validation Loss**

![MobileNetV2 Loss Curve](results/visualizations/mobilenetv2_loss_curve.png)

**Observations**

- Initial training improved the pretrained model's classification performance.
- Fine-tuning began after the initial 20 epochs.
- Validation accuracy improved during fine-tuning.
- Best validation accuracy reached 89.55%.
- Fine-tuning produced a stronger final model, although a training-validation performance gap remained.

---

## 12. Confusion Matrix Analysis

Confusion matrices are generated for both models to evaluate classification performance across individual classes.

### 12.1 Custom CNN Confusion Matrix

![Custom CNN Confusion Matrix](results/visualizations/cnn_confusion_matrix.png)

**Observations**

- Frog achieved the highest number of correct predictions: 960 out of 1,000.
- Automobile achieved 930 correct predictions.
- Cat had the lowest number of correct predictions: 582.
- Bird, Cat, and Deer showed noticeable confusion with Frog.
- Cat and Dog were frequently confused.

### 12.2 MobileNetV2 Confusion Matrix

![MobileNetV2 Confusion Matrix](results/visualizations/mobilenetv2_confusion_matrix.png)

**Observations**

- Ship achieved 958 correct predictions.
- Automobile achieved 942 correct predictions.
- Frog achieved 942 correct predictions.
- Cat had the lowest number of correct predictions: 750.
- Cat and Dog remained challenging categories.
- Overall, the diagonal values are stronger than those of the Custom CNN, indicating better class-wise classification.

---

## 13. Inference and Sample Predictions

An inference demonstration is included to show how both trained models classify previously unseen test images.

For each sample image, the visualization displays:

- Actual class label.
- Predicted class label.
- Prediction confidence percentage.
- Correct or incorrect classification status.

Green labels indicate correct predictions, while red labels indicate incorrect predictions.

### 13.1 Custom CNN – Sample Predictions

![Custom CNN Sample Predictions](results/visualizations/cnn_sample_predictions.png)

**Sample Demonstration Result:**

- Total sample images: 10
- Correct predictions: 7
- Incorrect predictions: 3

### 13.2 MobileNetV2 – Sample Predictions

![MobileNetV2 Sample Predictions](results/visualizations/mobilenetv2_sample_predictions.png)

**Sample Demonstration Result:**

- Total sample images: 10
- Correct predictions: 9
- Incorrect predictions: 1

Both models use the same selected test-image indices for this demonstration, allowing a direct comparison.

Prediction confidence represents the model's estimated probability for its predicted class. A high confidence score does not guarantee that the prediction is correct.

---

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

---

## 15. Comparative Analysis

### 15.1 Overall Model Comparison

Both models are compared using their official test-set results.

| Evaluation Metric | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Test Accuracy | 79.77% | **89.36%** |
| Test Loss | 0.6084 | **0.3575** |
| Macro Precision | 81.38% | **89.33%** |
| Macro Recall | 79.77% | **89.36%** |
| Macro F1-Score | 79.60% | **89.30%** |
| Weighted F1-Score | 79.60% | **89.30%** |

### 15.2 Performance Visualization

![Custom CNN vs MobileNetV2](results/visualizations/model_performance_comparison.png)

### 15.3 Comparative Findings

- MobileNetV2 achieved 89.36% test accuracy, compared with 79.77% for the Custom CNN.
- The accuracy improvement was 9.59 percentage points.
- MobileNetV2 achieved a lower test loss.
- MobileNetV2 achieved a higher macro F1-score, indicating stronger performance across the ten classes.
- The pretrained architecture performed better on visually challenging categories.
- Both models still experienced errors when distinguishing visually similar animal classes.

**Overall Result:** MobileNetV2 achieved better performance than the Custom CNN on the CIFAR-10 test dataset.

The model comparison values are also available in:

`results/model_comparison.csv`

---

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

---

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

---

## 18. Key Observations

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

MobileNetV2 achieved the better overall result, with 89.36% test accuracy and an 89.30% macro F1-score, outperforming the Custom CNN.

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
