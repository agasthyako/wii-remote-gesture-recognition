import os
import json
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Masking, Dropout, Bidirectional
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.regularizers import l2

from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split

# Directory containing gesture datanhy
DATA_DIR = "gesturesLegacy"

# Preprocessing function
def load_data(data_dir):
    gestures = []
    labels = []
    label_map = {}
    current_label = 0

    for gesture_name in os.listdir(data_dir):
        gesture_path = os.path.join(data_dir, gesture_name)
        if os.path.isdir(gesture_path):
            label_map[gesture_name] = current_label
            for file in os.listdir(gesture_path):
                file_path = os.path.join(gesture_path, file)
                with open(file_path, 'r') as f:
                    data = json.load(f)
                    # Extract relevant motion data and compute time differences
                    sequence = []
                    for i, d in enumerate(data):
                        if i == 0:
                            delta_time = 0  # No previous timestamp for the first entry
                        else:
                            delta_time = data[i]["timestamp"] - data[0]["timestamp"]
                        sequence.append(
                            [d["acc_x"], d["acc_y"], d["acc_z"], d["roll"], d["pitch"], d["yaw"], delta_time])
                    gestures.append(sequence)
                    labels.append(current_label)
            current_label += 1

    return gestures, labels, label_map


# Load and preprocess data
gestures, labels, label_map = load_data(DATA_DIR)
gestures_padded = pad_sequences(gestures, padding='post', dtype='float32')
labels_categorical = to_categorical(labels)

# Train-test split
X_train, X_val, y_train, y_val = train_test_split(gestures_padded, labels_categorical, test_size=0.2, random_state=42)
# Build LSTM model with added layers
model = Sequential([
    Masking(mask_value=0.0, input_shape=(None, 7)), # Mask padded values (7 features: 6 motion + 1 time delta)

    # Original Bidirectional LSTM layer
    Bidirectional(LSTM(
        48, # Keep current units
        return_sequences=False, # This layer should output a single vector per sequence
        recurrent_dropout=0.3,
        kernel_regularizer=l2(0.002),
        recurrent_regularizer=l2(0.002),
        activation='relu' # Added activation as per sample (or keep default 'tanh' if preferred)
    )),

    # Added an intermediate Dense layer as per the sample (Dense(32, activation='relu'))
    Dense(32, activation='relu'), # You can adjust units (e.g., 64, 128) if 32 is too small/large

    # Added Dropout layer after the intermediate Dense layer
    Dropout(0.1), # Apply dropout after the intermediate dense layer, similar to your original dropout placement

    # Final Dense layer for classification
    Dense(len(label_map), activation='softmax', kernel_regularizer=l2(0.001))
])

# Model Compilation: Configures the model for training
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Print model summary to see the new architecture
model.summary()

# Early Stopping: Stop training when val_accuracy doesn't improve
early_stopping = EarlyStopping(
    monitor='val_accuracy',
    patience=5, # Keep patience relatively high
    restore_best_weights=True
)

# Reduce Learning Rate on Plateau: Reduce learning rate when val_accuracy stops improving
reduce_lr = ReduceLROnPlateau(
    monitor='val_accuracy', # Monitor the same metric as Early Stopping
    factor=0.5,             # Reduce the learning rate
    patience=2,             # Number of epochs with no improvement after which learning rate will be reduced
    min_lr=0.0001,          # The lower bound on the learning rate.
    verbose=1
)

# Train the model
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=200,
    batch_size=32,
    callbacks=[early_stopping, reduce_lr]
)


print("Training finished. Best validation accuracy:", max(history.history['val_accuracy']))

# --- Add plotting code here ---

# Get the accuracy and validation accuracy from the history object
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']

# Get the number of epochs
epochs_range = range(len(acc))

# Create the plot
plt.figure(figsize=(12, 8))

# Plot training and validation accuracy
plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')

# Add title and labels
plt.title('Training and Validation Accuracy per Epoch')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')

# Add a legend
plt.legend(loc='lower right')

# Add a grid for better readability
plt.grid(True)

# Show the plot
plt.show()

# Save the model
model.save("gesture_model_4_6.keras")


# Real-time prediction function
def predict_gesture(model, motion_sequence):
    # Preprocess motion sequence
    motion_sequence_padded = pad_sequences([motion_sequence], maxlen=gestures_padded.shape[1], padding='post',
                                           dtype='float32')
    prediction = model.predict(motion_sequence_padded)
    predicted_label = np.argmax(prediction)
    return next(key for key, value in label_map.items() if value == predicted_label)

# Example for real-time gesture recognition
# Assuming `real_time_motion_data` is a list of motion data from the Wii Remote
# real_time_motion_data = [[acc_x, acc_y, acc_z, roll, pitch, yaw, delta_time], ...]
# recognized_gesture = predict_gesture(model, real_time_motion_data)
# print("Recognized Gesture:", recognized_gesture)