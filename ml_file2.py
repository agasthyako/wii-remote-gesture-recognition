import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Masking
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from scipy.interpolate import interp1d
import random

# Paths to the folders containing gesture data
base_dir = "gesturesLegacy"
gesture_folders = [os.path.join(base_dir, folder) for folder in ["circle", "bolt", "z", "m", "trash"]]

# Augmentation Methods
def augment_with_peak_scaling(data, scaling_factors):
    augmented_data = []
    for sequence in data:
        for factor in scaling_factors:
            scaled_sequence = [[value * factor for value in point] for point in sequence]
            augmented_data.append(scaled_sequence)
    return augmented_data

def augment_with_time_scaling(data, scaling_factors):
    augmented_data = []
    for sequence in data:
        original_length = len(sequence)
        for factor in scaling_factors:
            new_length = int(original_length * factor)
            x_original = np.linspace(0, 1, original_length)
            x_new = np.linspace(0, 1, new_length)
            interpolated_sequence = [
                interp1d(x_original, [point[dim] for point in sequence], kind='linear')(x_new)
                for dim in range(len(sequence[0]))
            ]
            augmented_sequence = np.array(interpolated_sequence).T.tolist()
            augmented_data.append(augmented_sequence)
    return augmented_data

def augment_with_noise(data, noise_level=0.1):
    augmented_data = []
    for sequence in data:
        noisy_sequence = [
            [value + random.uniform(-noise_level, noise_level) for value in point]
            for point in sequence
        ]
        augmented_data.append(noisy_sequence)
    return augmented_data

def augment_with_offset(data, offset_range=(-0.5, 0.5)):
    augmented_data = []
    for sequence in data:
        offset = [random.uniform(*offset_range) for _ in range(len(sequence[0]))]
        shifted_sequence = [[value + offset[dim] for dim, value in enumerate(point)] for point in sequence]
        augmented_data.append(shifted_sequence)
    return augmented_data

# Function to load raw data from JSON files and assign labels
def load_raw_data(gesture_folders):
    raw_data = []
    labels = []
    for label, folder in enumerate(gesture_folders):
        for file_name in os.listdir(folder):
            if file_name.endswith(".json"):
                file_path = os.path.join(folder, file_name)
                with open(file_path, "r") as file:
                    data = json.load(file)
                    firstTime = data[0]["timestamp"]
                    gesture_sequence = [
                        [
                            entry["timestamp"]-firstTime, entry["acc_x"], entry["acc_y"], entry["acc_z"],  # Accelerometer data
                            entry["roll"], entry["pitch"], entry["yaw"]  # Gyroscope data
                        ]
                        for entry in data
                    ]
                    raw_data.append(gesture_sequence)
                    labels.append(label)
    return raw_data, np.array(labels)

# Data Augmentation Integration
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

# # Normalize accelerometer and gyroscope data
# def normalize_data(data):
#     flattened = np.vstack(data)
#     acc_data = flattened[:, 1:4]
#     gyro_data = flattened[:, 4:]
#
#     acc_mean, acc_std = np.mean(acc_data, axis=0), np.std(acc_data, axis=0)
#     gyro_mean, gyro_std = np.mean(gyro_data, axis=0), np.std(gyro_data, axis=0)
#
#     acc_std[acc_std == 0] = 1
#     gyro_std[gyro_std == 0] = 1
#
#     normalized_data = [
#         (np.array(seq) - np.hstack([[0], acc_mean, gyro_mean])) /
#         np.hstack([[1], acc_std, gyro_std])
#         for seq in data
#     ]
#     return normalized_data

# Prepare sequences with padding
def prepare_sequences(data, labels, max_length=None):
    padded_data = pad_sequences(data, maxlen=max_length, dtype="float32", padding="post", truncating="post")
    return padded_data, np.array(labels)

# Function to build an LSTM model with masking
def build_lstm_model(input_shape, num_classes):
    model = Sequential([
        Masking(mask_value=0.0, input_shape=input_shape),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(64),
        Dropout(0.2),
        Dense(64, activation="relu"),
        Dense(num_classes, activation="softmax")
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

# Main workflow
def main():
    raw_data, labels = load_raw_data(gesture_folders)

    # Data Augmentation
    scaling_factors = [0.8, 1.0, 1.2]
    time_factors = [0.8, 1.0, 1.2]
    noise_level = 0.05
    offset_range = (-0.2, 0.2)

    augmented_data, augmented_labels = augment_data(raw_data, labels, scaling_factors, time_factors, noise_level, offset_range)
    combined_data = raw_data + augmented_data
    combined_labels = np.concatenate([labels, augmented_labels])

    # Normalize and prepare sequences

    max_length = max(len(seq) for seq in combined_data)
    print(max_length)
    sequences, sequence_labels = prepare_sequences(combined_data, combined_labels, max_length)

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(sequences, sequence_labels, test_size=0.3, random_state=42)

    # Build and train the model
    model = build_lstm_model(input_shape=(max_length, sequences.shape[2]), num_classes=len(gesture_folders))
    model.fit(X_train, y_train, epochs=8, batch_size=64, validation_data=(X_test, y_test))

    # Save the model
    model.save("gesture_lstm_model2.keras")
    print("Model saved as gesture_lstm_model2.keras")

if __name__ == "__main__":
    main()
