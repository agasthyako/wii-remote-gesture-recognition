import os
import json
import numpy as np
import matplotlib.pyplot as plt
import random
from scipy.interpolate import interp1d

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Masking, Dropout, Bidirectional
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.regularizers import l2

from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split

# Directory containing gesture data
DATA_DIR = "gesturesLegacy"

#os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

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
                            base_time = d["timestamp"]
                        else:
                            delta_time = d["timestamp"] - base_time
                        sequence.append(
                            [d["acc_x"], d["acc_y"], d["acc_z"], d["roll"], d["pitch"], d["yaw"], delta_time])
                    gestures.append(sequence)
                    labels.append(current_label)
            current_label += 1

    return gestures, labels, label_map

# --- Data Augmentation Methods (fixed to avoid altering delta_time) ---
def augment_with_peak_scaling(data, scaling_factors):
    augmented_data = []
    for sequence in data:
        for factor in scaling_factors:
            scaled_sequence = [
                [value * factor if idx < 6 else value for idx, value in enumerate(point)]
                for point in sequence
            ]
            augmented_data.append(scaled_sequence)
    return augmented_data

def augment_with_time_scaling(data, scaling_factors):
    augmented_data = []
    for sequence in data:
        original_length = len(sequence)
        if original_length < 2:
            continue  # can't interpolate single-point sequence
        for factor in scaling_factors:
            new_length = max(2, int(original_length * factor))
            x_original = np.linspace(0, 1, original_length)
            x_new = np.linspace(0, 1, new_length)
            # Interpolate only the first 6 features; keep delta_time as a linear ramp
            interpolated_features = [
                interp1d(x_original, [point[dim] for point in sequence], kind='linear')(x_new)
                for dim in range(6)
            ]
            # New delta_times: linearly spaced from 0 to original max delta_time
            max_time = sequence[-1][6] if original_length > 1 else 0
            interpolated_time = np.linspace(0, max_time, new_length)
            augmented_sequence = []
            for i in range(new_length):
                augmented_sequence.append([interpolated_features[dim][i] for dim in range(6)] + [interpolated_time[i]])
            augmented_data.append(augmented_sequence)
    return augmented_data

def augment_with_noise(data, noise_level=0.1):
    augmented_data = []
    for sequence in data:
        noisy_sequence = [
            [value + random.uniform(-noise_level, noise_level) if idx < 6 else value for idx, value in enumerate(point)]
            for point in sequence
        ]
        augmented_data.append(noisy_sequence)
    return augmented_data

def augment_with_offset(data, offset_range=(-0.5, 0.5)):
    augmented_data = []
    for sequence in data:
        offset = [random.uniform(*offset_range) for _ in range(6)]
        shifted_sequence = [
            [value + offset[dim] if dim < 6 else value for dim, value in enumerate(point)]
            for point in sequence
        ]
        augmented_data.append(shifted_sequence)
    return augmented_data

def augment_data(data, labels, scaling_factors, time_factors, noise_level, offset_range):
    augmented_data = []
    augmented_labels = []

    for sequence, label in zip(data, labels):
        # Peak Scaling
        scaled_data = augment_with_peak_scaling([sequence], scaling_factors)
        augmented_data.extend(scaled_data)
        augmented_labels.extend([label] * len(scaled_data))

        # Time Scaling
        time_scaled_data = augment_with_time_scaling([sequence], time_factors)
        augmented_data.extend(time_scaled_data)
        augmented_labels.extend([label] * len(time_scaled_data))

        # Noise Addition
        noisy_data = augment_with_noise([sequence], noise_level)
        augmented_data.extend(noisy_data)
        augmented_labels.extend([label] * len(noisy_data))

        # Offset Shifting
        offset_data = augment_with_offset([sequence], offset_range)
        augmented_data.extend(offset_data)
        augmented_labels.extend([label] * len(offset_data))

    return augmented_data, augmented_labels

# Load and preprocess data
gestures, labels, label_map = load_data(DATA_DIR)

# --------- DATA AUGMENTATION ---------
scaling_factors = [0.9, 1.1]
time_factors = [0.8, 1.2]
noise_level = 0.07
offset_range = (-0.2, 0.2)

aug_gestures, aug_labels = augment_data(
    gestures, labels,
    scaling_factors=scaling_factors,
    time_factors=time_factors,
    noise_level=noise_level,
    offset_range=offset_range
)

# Combine original and augmented data
combined_gestures = gestures + aug_gestures
combined_labels = labels + aug_labels

# Pad and encode
gestures_padded = pad_sequences(combined_gestures, padding='post', dtype='float32')
labels_categorical = to_categorical(combined_labels)

# Train-test split (after augmentation)
X_train, X_val, y_train, y_val = train_test_split(
    gestures_padded, labels_categorical, test_size=0.2, random_state=42
)

# Build LSTM model
model = Sequential([
    Masking(mask_value=0.0, input_shape=(None, 7)),  # 6 motion + 1 time delta
    Bidirectional(LSTM(
        96,
        return_sequences=False,
        recurrent_dropout=0,
        kernel_regularizer=l2(0.003),
        recurrent_regularizer=None
    )),
    Dropout(0.6),
    Dense(len(label_map), activation='softmax', kernel_regularizer=l2(0.003))
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

early_stopping = EarlyStopping(
    monitor='val_accuracy',
    patience=30,
    restore_best_weights=True
)
reduce_lr = ReduceLROnPlateau(
    monitor='val_accuracy',
    factor=0.8,
    patience=7,
    min_lr=0.0003,
    verbose=1
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=200,
    batch_size=64,
    callbacks=[early_stopping, reduce_lr]
)

print("Training finished. Best validation accuracy:", max(history.history['val_accuracy']))

# Plotting code
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
epochs_range = range(len(acc))

plt.figure(figsize=(12, 8))
plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.title('Training and Validation Accuracy per Epoch')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()

model.save("gesture_model_4.5DataAug.keras")

# Real-time prediction function
def predict_gesture(model, motion_sequence):
    motion_sequence_padded = pad_sequences([motion_sequence], maxlen=gestures_padded.shape[1], padding='post',
                                           dtype='float32')
    prediction = model.predict(motion_sequence_padded)
    predicted_label = np.argmax(prediction)
    return next(key for key, value in label_map.items() if value == predicted_label)

# Example:
# real_time_motion_data = [[acc_x, acc_y, acc_z, roll, pitch, yaw, delta_time], ...]
# recognized_gesture = predict_gesture(model, real_time_motion_data)
# print("Recognized Gesture:", recognized_gesture)