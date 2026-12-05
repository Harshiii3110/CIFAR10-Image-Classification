\# CIFAR-10 Image Classification Using Deep Learning



A comparative deep learning project implementing a Custom Convolutional Neural Network (CNN) and MobileNetV2 Transfer Learning for image classification using the CIFAR-10 dataset.



\## Project Overview



This project implements and compares two deep learning models to classify images into 10 categories.



The models include:

\- \*\*Custom CNN:\*\* A convolutional neural network designed and trained from scratch.

\- \*\*MobileNetV2:\*\* An ImageNet-pretrained model adapted to CIFAR-10 using transfer learning and fine-tuning.



The objective is to compare both approaches using accuracy, loss, precision, recall, F1-score, confusion matrices, and sample predictions.



\## Dataset Description



\*\*Dataset:\*\* CIFAR-10



\- Total images: 60,000

\- Training images: 50,000

\- Testing images: 10,000

\- Image dimensions: 32 × 32 pixels

\- Image channels: 3 (RGB)

\- Number of classes: 10



\### Classes



Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck.



\### Dataset Split



The original training dataset was divided into:



\- Training set: 40,000 images

\- Validation set: 10,000 images

\- Testing set: 10,000 images



A stratified split was used to maintain class distribution.



\## Technologies Used



\- Python

\- TensorFlow and Keras

\- NumPy

\- Pandas

\- Matplotlib

\- Seaborn

\- Scikit-learn

\- Google Colab



\## Models Implemented



\### 1. Custom CNN



A convolutional neural network trained from scratch.



\*\*Architecture:\*\*

\- Three convolutional blocks using 32, 64, and 128 filters.

\- Batch Normalization.

\- ReLU activation.

\- Max Pooling.

\- Dropout for regularization.

\- Global Average Pooling.

\- Dense layer with 128 neurons.

\- Softmax output layer with 10 classes.



\*\*Training Configuration:\*\*



| Parameter | Value |

|---|---|

| Optimizer | Adam |

| Learning Rate | 0.001 |

| Batch Size | 64 |

| Maximum Epochs | 50 |

| Early Stopping | Enabled |

| Learning Rate Reduction | Enabled |



\### 2. MobileNetV2 Transfer Learning



MobileNetV2 pretrained on ImageNet was adapted for CIFAR-10 classification.



\*\*Architecture:\*\*

\- Pretrained MobileNetV2 feature extractor.

\- Input image size: 96 × 96.

\- Global Average Pooling.

\- Batch Normalization.

\- Dropout.

\- Dense layer with 128 neurons.

\- Softmax output layer with 10 classes.



\*\*Training Configuration:\*\*



| Parameter | Value |

|---|---|

| Optimizer | Adam |

| Initial Learning Rate | 0.001 |

| Fine-tuning Learning Rate | 0.00001 |

| Batch Size | 64 |

| Initial Training Epochs | 20 |

| Fine-tuning Epochs | 10 |

| Batch Normalization during Fine-tuning | Frozen |



\## Model Performance



Both models were evaluated on the official CIFAR-10 test dataset containing 10,000 images.



| Evaluation Metric | Custom CNN | MobileNetV2 |

|---|---:|---:|

| Test Accuracy | 79.77% | 89.36% |

| Test Loss | 0.6084 | 0.3575 |

| Macro F1-Score | 79.60% | 89.30% |

| Weighted F1-Score | 79.60% | 89.30% |



\*\*Key Result:\*\* MobileNetV2 achieved 9.59 percentage points higher test accuracy than the Custom CNN.



\## Evaluation and Visualizations



The project includes:



\- Dataset exploration and class distribution.

\- Image visualization.

\- Data preprocessing and augmentation.

\- Training and validation accuracy curves.

\- Training and validation loss curves.

\- Confusion matrices for both models.

\- Classification reports.

\- Sample predictions with confidence scores.

\- Model performance comparison chart.

\- Prediction logs for all 10,000 test images from each model.



\## Project Structure



```text

CIFAR10-Image-Classification/

│

├── models/

│   ├── final\_custom\_cnn.keras

│   └── final\_mobilenetv2.keras

│

├── results/

│   ├── visualizations/

│   │   ├── cnn\_accuracy\_curve.png

│   │   ├── cnn\_loss\_curve.png

│   │   ├── cnn\_confusion\_matrix.png

│   │   ├── cnn\_sample\_predictions.png

│   │   ├── mobilenetv2\_accuracy\_curve.png

│   │   ├── mobilenetv2\_loss\_curve.png

│   │   ├── mobilenetv2\_confusion\_matrix.png

│   │   ├── mobilenetv2\_sample\_predictions.png

│   │   └── model\_performance\_comparison.png

│   │

│   ├── predictions/

│   │   ├── cnn\_prediction\_logs.csv

│   │   └── mobilenetv2\_prediction\_logs.csv

│   │

│   └── model\_comparison.csv

│

├── notebooks/

│   └── CIFAR10\_Image\_Classification.ipynb

│

├── README.md

└── requirements.txt

```



\## Installation and Execution



\### 1. Clone the Repository



```bash

git clone <your-repository-url>

cd CIFAR10-Image-Classification

```



\### 2. Install Dependencies



```bash

pip install -r requirements.txt

```



\### 3. Run the Notebook



Open the notebook in Google Colab or Jupyter Notebook.



Execute the cells sequentially to reproduce the dataset preparation, model training, evaluation, and visualizations.



The CIFAR-10 dataset is loaded using the TensorFlow Keras dataset loader.



\## Key Findings



\- MobileNetV2 achieved better overall test performance than the Custom CNN.

\- Transfer learning and fine-tuning improved classification performance.

\- Both models experienced difficulty distinguishing certain visually similar animal classes.

\- Confusion matrices helped identify class-wise classification errors.

\- Prediction confidence provided additional insight into model outputs.



\## Conclusion



This project demonstrates the implementation and comparison of a CNN trained from scratch and a pretrained MobileNetV2 model for CIFAR-10 image classification.



The experimental results show that MobileNetV2 achieved stronger classification performance, demonstrating the benefits of transfer learning and fine-tuning for image classification tasks.



\## Future Improvements



\- Experiment with additional CNN architectures.

\- Apply advanced data augmentation techniques.

\- Tune hyperparameters to improve class-wise performance.

\- Explore other pretrained architectures.

\- Develop an interactive image classification application.

