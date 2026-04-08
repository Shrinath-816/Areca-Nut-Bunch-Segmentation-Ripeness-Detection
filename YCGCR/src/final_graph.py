import matplotlib.pyplot as plt
import numpy as np

# Data for the plot (replace with your actual values)
epochs = ['5 Epochs', '10 Epochs', '25 Epochs', '50 Epochs']
hsv_testing = [50, 55, 50, 78]   # Testing accuracy for HSV
ycgcr_testing = [65, 65, 70, 85] # Testing accuracy for YCgCr

# Bar width and positions
bar_width = 0.35
x = np.arange(len(epochs))

# Create the bar plot
plt.bar(x - bar_width / 2, hsv_testing, width=bar_width, label='HSV - Testing', color='skyblue')
plt.bar(x + bar_width / 2, ycgcr_testing, width=bar_width, label='YCgCr - Testing', color='lightcoral')

# Add details to the plot
plt.xlabel('Epochs')
plt.ylabel('Testing Accuracy (%)')
plt.title('HSV vs YCgCr Testing Accuracy Across Epochs')
plt.xticks(x, epochs)
plt.ylim(0, 100)
plt.legend()

# Show the plot
plt.tight_layout()
plt.show()
