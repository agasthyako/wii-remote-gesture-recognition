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

# Load and preprocess data
gestures, labels, label_map = load_data(DATA_DIR)
gestures_padded = pad_sequences(gestures, padding='post', dtype='float32')
labels = np.array(labels)
n_classes = len(label_map)
labels_categorical = to_categorical(labels, num_classes=n_classes)

# K-Fold Cross Validation
NUM_FOLDS = 5
skf = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=42)
fold_accuracies = []
fold_histories = []

for fold, (train_idx, val_idx) in enumerate(skf.split(gestures_padded, labels)):
    print(f"\n--- Fold {fold+1}/{NUM_FOLDS} ---")
    X_train, X_val = gestures_padded[train_idx], gestures_padded[val_idx]
    y_train, y_val = labels_categorical[train_idx], labels_categorical[val_idx]

    # Build model (new instance for each fold)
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
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=200,
        batch_size=32,
        callbacks=[early_stopping, reduce_lr],
        verbose=2
    )

    # Save best val accuracy for this fold
    best_val_acc = max(history.history['val_accuracy'])
    fold_accuracies.append(best_val_acc)
    fold_histories.append(history)

    print(f"Best validation accuracy for fold {fold+1}: {best_val_acc:.4f}")

# Summary statistics
print("\n--- Cross-Validation Results ---")
print("Fold Accuracies:", fold_accuracies)
print(f"Mean Val Accuracy: {np.mean(fold_accuracies):.4f}, Std: {np.std(fold_accuracies):.4f}")

# Plot validation accuracy for each fold
plt.figure(figsize=(12, 8))
for i, hist in enumerate(fold_histories):
    plt.plot(hist.history['val_accuracy'], label=f'Fold {i+1}')
plt.title('Validation Accuracy per Epoch for Each Fold')
plt.xlabel('Epochs')
plt.ylabel('Validation Accuracy')
plt.legend()
plt.grid(True)
plt.show()

# Optionally save the last trained model
model.save("gesture_model_kfold_last.keras")

# Real-time prediction function (using the last model)
def predict_gesture(model, motion_sequence):
    motion_sequence_padded = pad_sequences([motion_sequence], maxlen=gestures_padded.shape[1], padding='post',
                                           dtype='float32')
    prediction = model.predict(motion_sequence_padded)
    predicted_label = np.argmax(prediction)
    return next(key for key, value in label_map.items() if value == predicted_label)

# Example for real-time gesture recognition
# real_time_motion_data = [[acc_x, acc_y, acc_z, roll, pitch, yaw, delta_time], ...]
# recognized_gesture = predict_gesture(model, real_time_motion_data)
# print("Recognized Gesture:", recognized_gesture)