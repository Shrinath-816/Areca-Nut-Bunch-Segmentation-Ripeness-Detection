import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

# Load the trained YCgCr model
model_path = 'models/ycgcr_25.h5'  # Update with the correct model path
model = tf.keras.models.load_model(model_path)

# Load test data
X_test = np.load('data/X_test.npy')  # Ensure correct YCgCr data path
y_test = np.load('data/y_test.npy')  # Target labels remain the same

# Load train data to calculate training accuracy
X_train = np.load('data/X_train.npy')  # Ensure correct YCgCr data path
y_train = np.load('data/y_train.npy')

# 1. **Training Accuracy**
train_loss, train_accuracy = model.evaluate(X_train, y_train, verbose=1)
print(f"Training Accuracy: {train_accuracy * 100:.2f}%")

# 2. **Testing Accuracy**
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=1)
print(f"Testing Accuracy: {test_accuracy * 100:.2f}%")

# 3. **Predictions on the Test Set**
y_pred_probs = model.predict(X_test)
y_pred = (y_pred_probs > 0.5).astype(int)  # Convert probabilities to binary predictions (0 or 1)

# 4. **Confusion Matrix**
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

# Visualize Confusion Matrix
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Unripe', 'Ripe'], yticklabels=['Unripe', 'Ripe'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix (YCgCr Model for 25 epoch)')
plt.show()

# 5. **Classification Report (Precision, Recall, F1-Score)**
report = classification_report(y_test, y_pred, target_names=['Unripe', 'Ripe'])
print("\nClassification Report:\n", report)

# 6. **Calculate Metrics Individually**
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
test_accuracy = accuracy_score(y_test, y_pred)

print(f"Precision: {precision * 100:.2f}%")
print(f"Recall: {recall * 100:.2f}%")
print(f"F1 Score: {f1 * 100:.2f}%")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
