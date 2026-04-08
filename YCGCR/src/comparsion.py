import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# Paths for the model histories
HSV_HISTORY_PATH = "D:/coding/MINI PROJECT - Copy/HSV/data/hsv_history_10.npy"
YCgCr_HISTORY_PATH = 'data/history_ycgcr_10.npy'

# Load the histories
hsv_history = np.load(HSV_HISTORY_PATH, allow_pickle=True).item()
ycgcr_history = np.load(YCgCr_HISTORY_PATH, allow_pickle=True).item()

# Streamlit app
st.title("Model Comparison: HSV vs YCgCr(10 epoch)")
st.write("Compare the performance of HSV and YCgCr models based on training and testing accuracy.")

# Plot training and testing accuracy
st.subheader("Training vs Testing Accuracy")

# Initialize a matplotlib figure
fig, ax = plt.subplots(figsize=(10, 6))

# Plot HSV model accuracy
ax.plot(hsv_history['accuracy'], label='HSV - Training Accuracy', linestyle='-', color='blue')
ax.plot(hsv_history['val_accuracy'], label='HSV - Testing Accuracy', linestyle='--', color='lightblue')

# Plot YCgCr model accuracy
ax.plot(ycgcr_history['accuracy'], label='YCgCr - Training Accuracy', linestyle='-', color='red')
ax.plot(ycgcr_history['val_accuracy'], label='YCgCr - Testing Accuracy', linestyle='--', color='#FFCC00')  # Orangish Yellow

# Customize the plot
ax.set_title('Training and Testing Accuracy of HSV and YCgCr Models for 10 epochs')
ax.set_xlabel('Epochs')
ax.set_ylabel('Accuracy')
ax.legend(loc='lower right')
ax.grid(True)

# Show the plot
st.pyplot(fig)

# Add option to save the plot
st.subheader("Save the Plot")
save_button = st.button("Download Plot as Image")

if save_button:
    fig.savefig("model_comparison_plot_10.png", dpi=300)
    st.success("Plot saved as 'model_comparison_plot_10.png' in the current directory.")
    with open("model_comparison_plot.png", "rb") as file:
        st.download_button(
            label="Download Plot",
            data=file,
            file_name="model_comparison_plot_10.png",
            mime="image/png"
        )

# Display conclusion
st.subheader("Conclusion")
st.write("""
- Analyze the graphs above to compare the training and testing performance of HSV and YCgCr models.
- Look for any overfitting, underfitting, or better generalization across the two models.
""")
