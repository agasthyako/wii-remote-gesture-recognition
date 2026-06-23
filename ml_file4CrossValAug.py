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
from sklearn.model_selection import StratifiedKFold

# Directory containing gesture data
DATA_DIR = "gesturesLegacy"

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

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
                    sequence = []
                    for i, d in enumerate(data):
                        if i == 0:
                            delta_time = 0
                        else:
                            delta_time = data[i]["timestamp"] - data[0]["timestamp"]
                        sequence.append(
                            [d["acc_x"], d["acc_y"], d["acc_z"], d["roll"], d["pitch"], d["yaw"], delta_time])
                    gestures.append(sequence)
                    labels.append(current_label)
            current_label += 1

    return gestures, labels, label_map

# --- Data Augmentation Methods ---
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
            continue
        for factor in scaling_factors:
            new_length = max(2, int(original_length * factor))
            x_original = np.linspace(0, 1, original_length)
            x_new = np.linspace(0, 1, new_length)
            interpolated_features = [
                interp1d(x_original, [point[dim] for point in sequence], kind='linear')(x_new)
                for dim in range(6)
            ]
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
        scaled_data = augment_with_peak_scaling([sequence], scaling_factors)
        augmented_data.extend(scaled_data)
        augmented_labels.extend([label] * len(scaled_data))

        time_scaled_data = augment_with_time_scaling([sequence], time_factors)
        augmented_data.extend(time_scaled_data)
        augmented_labels.extend([label] * len(time_scaled_data))

        noisy_data = augment_with_noise([sequence], noise_level)
        augmented_data.extend(noisy_data)
        augmented_labels.extend([label] * len(noisy_data))

        offset_data = augment_with_offset([sequence], offset_range)
        augmented_data.extend(offset_data)
        augmented_labels.extend([label] * len(offset_data))

    return augmented_data, augmented_labels

# Load and preprocess data
gestures, labels, label_map = load_data(DATA_DIR)
gestures = np.array(gestures, dtype=object)
labels = np.array(labels)
n_classes = len(label_map)

# K-Fold Cross Validation with Augmentation
NUM_FOLDS = 5
skf = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=42)
fold_accuracies = []
fold_histories = []

scaling_factors = [0.9, 1.1]
time_factors = [0.8, 1.2]
noise_level = 0.07
offset_range = (-0.2, 0.2)

for fold, (train_idx, val_idx) in enumerate(skf.split(gestures, labels)):
    print(f"\n--- Fold {fold+1}/{NUM_FOLDS} ---")

    # Get original train/validation splits
    X_train_raw = gestures[train_idx]
    y_train_raw = labels[train_idx]
    X_val_raw = gestures[val_idx]
    y_val_raw = labels[val_idx]

    # Augment only the training data
    aug_gestures, aug_labels = augment_data(
        X_train_raw, y_train_raw,
        scaling_factors=scaling_factors,
        time_factors=time_factors,
        noise_level=noise_level,
        offset_range=offset_range
    )
    # Combine originals and augments for training
    X_train_full = list(X_train_raw) + aug_gestures
    y_train_full = list(y_train_raw) + aug_labels

    # Pad sequences and one-hot encode labels
    maxlen = max([len(seq) for seq in X_train_full + list(X_val_raw)])
    X_train_padded = pad_sequences(X_train_full, maxlen=maxlen, padding='post', dtype='float32')
    X_val_padded = pad_sequences(X_val_raw, maxlen=maxlen, padding='post', dtype='float32')

    y_train_categorical = to_categorical(y_train_full, num_classes=n_classes)
    y_val_categorical = to_categorical(y_val_raw, num_classes=n_classes)

    # Build model (fresh for each fold)
    model = Sequential([
        Masking(mask_value=0.0, input_shape=(None, 7)),
        Bidirectional(LSTM(
            96,
            return_sequences=False,
            recurrent_dropout=0,
            kernel_regularizer=l2(0.003),
            recurrent_regularizer=None,
            activation='tanh',
            recurrent_activation='sigmoid'
        )),
        Dropout(0.6),
        Dense(n_classes, activation='softmax', kernel_regularizer=l2(0.003))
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
        X_train_padded,
        y_train_categorical,
        validation_data=(X_val_padded, y_val_categorical),
        epochs=200,
        batch_size=32,
        callbacks=[early_stopping, reduce_lr],
        verbose=2
    )

    best_val_acc = max(history.history['val_accuracy'])
    fold_accuracies.append(best_val_acc)
    fold_histories.append(history)

    print(f"Best validation accuracy for fold {fold+1}: {best_val_acc:.4f}")

print("\n--- Cross-Validation Results ---")
print("Fold Accuracies:", fold_accuracies)
print(f"Mean Val Accuracy: {np.mean(fold_accuracies):.4f}, Std: {np.std(fold_accuracies):.4f}")

plt.figure(figsize=(12, 8))
for i, hist in enumerate(fold_histories):
    plt.plot(hist.history['val_accuracy'], label=f'Fold {i+1}')
plt.title('Validation Accuracy per Epoch for Each Fold')
plt.xlabel('Epochs')
plt.ylabel('Validation Accuracy')
plt.legend()
plt.grid(True)
plt.show()

# Optionally save last model
model.save("gesture_model_kfold_aug_last.keras")

def predict_gesture(model, motion_sequence, maxlen_from_training):
    motion_sequence_padded = pad_sequences([motion_sequence], maxlen=maxlen_from_training, padding='post', dtype='float32')
    prediction = model.predict(motion_sequence_padded)
    predicted_label = np.argmax(prediction)
    return next(key for key, value in label_map.items() if value == predicted_label)

# Example for real-time gesture recognition:
# recognized_gesture = predict_gesture(model, real_time_motion_data, maxlen)
# print("Recognized Gesture:", recognized_gesture)