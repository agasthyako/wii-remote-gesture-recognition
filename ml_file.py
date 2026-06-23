import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Masking
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split

# Paths to the folders containing gesture data
base_dir = "gesturesLegacy"
gesture_folders = [os.path.join(base_dir, folder) for folder in ["circle", "bolt", "z", "m", "trash"]]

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

# Normalize accelerometer and gyroscope data
def normalize_data(data):
    # Flatten sequences for normalization
    flattened = np.vstack(data)
    acc_data = flattened[:, :3]
    gyro_data = flattened[:, 3:]

    # Compute mean and std
    acc_mean, acc_std = np.mean(acc_data, axis=0), np.std(acc_data, axis=0)
    gyro_mean, gyro_std = np.mean(gyro_data, axis=0), np.std(gyro_data, axis=0)
    acc_std[acc_std == 0] = 1
    gyro_std[gyro_std == 0] = 1

    # Normalize sequences
    normalized_data = [
        (np.array(seq) - np.hstack([acc_mean, gyro_mean])) /
        np.hstack([acc_std, gyro_std])
        for seq in data
]
    return normalized_data

# Prepare sequences with padding
def prepare_sequences(data, labels, max_length=None):
    padded_data = pad_sequences(data, maxlen=max_length, dtype="float32", padding="post", truncating="post")
    print(padded_data)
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
    #normalized_data = normalize_data(raw_data)

    # Determine max sequence length dynamically
    max_length = max(len(seq) for seq in raw_data)

    # Prepare padded sequences
    sequences, sequence_labels = prepare_sequences(raw_data, labels, max_length)

    print(f"Total sequences: {len(sequences)}")
    print(f"Shape of a sequence: {sequences[0].shape}")

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(sequences, sequence_labels, test_size=0.3, random_state=42)

    # Build and train the model
    model = build_lstm_model(input_shape=(max_length, sequences.shape[2]), num_classes=len(gesture_folders))
    model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test))

    # Save the model
    model.save("gesture_lstm_model.keras")
    print("Model saved as gesture_lstm_model.keras")

if __name__ == "__main__":
    main()
