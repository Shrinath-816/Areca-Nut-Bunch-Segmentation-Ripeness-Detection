import numpy as np
import matplotlib.pyplot as plt

# Load saved training histories
hsv_history = np.load('data/history_hsv.npy', allow_pickle=True).item()
ycgcr_history = np.load('data/history_ycgcr.npy', allow_pickle=True).item()

# Extract accuracy from training history
hsv_accuracy = hsv_history['accuracy']
hsv_val_accuracy = hsv_history['val_accuracy']
ycgcr_accuracy = ycgcr_history['accuracy']
ycgcr_val_accuracy = ycgcr_history['val_accuracy']

# Dynamically set the epochs based on the number of data points
epochs_hsv = range(1, len(hsv_accuracy) + 1)
epochs_ycgcr = range(1, len(ycgcr_accuracy) + 1)

# Plot the training accuracy
plt.figure(figsize=(10, 6))
plt.plot(epochs_hsv, hsv_accuracy, label='HSV Training Accuracy', color='blue', linestyle='-', marker='o')
plt.plot(epochs_ycgcr, ycgcr_accuracy, label='YCgCr Training Accuracy', color='red', linestyle='--', marker='o')

# Plot the validation accuracy
plt.plot(epochs_hsv, hsv_val_accuracy, label='HSV Validation Accuracy', color='cyan', linestyle='-')
plt.plot(epochs_ycgcr, ycgcr_val_accuracy, label='YCgCr Validation Accuracy', color='orange', linestyle='--')

# Add labels, title, and legend
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Comparison of HSV and YCgCr Models: Training & Validation Accuracy')
plt.legend(loc='lower right')
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()
