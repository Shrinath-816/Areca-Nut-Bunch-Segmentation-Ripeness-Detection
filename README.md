# Areca Nut Bunch Segmentation & Ripeness Detection
# Overview

This project focuses on building a computer vision and deep learning system to detect areca nut bunches and classify their ripeness levels using image data.

The system leverages HSV and YCbCr color space transformations along with Convolutional Neural Networks (CNNs) to improve robustness under varying lighting conditions.

# Objectives
Segment areca nut bunches from raw images
Classify ripeness levels using deep learning
Improve model performance under real-world lighting variations
Build a reproducible and modular training pipeline
# Key Features
1. Image preprocessing using OpenCV
2. Color space transformations (HSV & YCbCr)
3. Deep learning-based classification (CNN)
4. Iterative model training and hyperparameter tuning
5. Performance comparison across multiple trained models
6. Dataset augmentation and structured train-test split

# Project Structure
├── dataset/
├── augmented_dataset/
├── X_train.npy
├── y_train.npy
├── X_test.npy
├── y_test.npy
├── train_model_hsv.py
├── prediction.py
├── comparison.py
├── hsv_1.h5 ... hsv_50.h5
├── history/
└── README.md
# Tech Stack
Python
TensorFlow 
OpenCV
NumPy
Deep Learning (CNN)
Computer Vision
Image Processing
# Methodology
1. Data Preprocessing
Image resizing and normalization
Conversion to HSV and YCbCr color spaces
Noise reduction and feature enhancement
2. Dataset Preparation
Train-test split using NumPy arrays
Data augmentation to improve generalization
3. Model Training
Built multiple CNN models
Iterative training (hsv_1 → hsv_50)
Hyperparameter tuning for performance optimization
4. Evaluation
Compared model performance using training history
Selected best-performing model based on accuracy and stability
5. Prediction
Implemented inference pipeline for real-time ripeness classification
# Results
Achieved consistent improvement across multiple training iterations
Models showed strong performance under varying lighting conditions
Demonstrated effective use of color-space-based feature engineering