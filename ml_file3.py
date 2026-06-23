import os
import json
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.sequence import pad_sequences


# 1. Load and preprocess with timestamps
def load_gestures(gestures_dir="gesturesLegacy"):
    X, y = [], []
    for gesture in os.listdir(gestures_dir):
        gesture_path = os.path.join(gestures_dir, gesture)
        if os.path.isdir(gesture_path):
            for file in os.listdir(gesture_path):
                if file.endswith(".json"):
                    with open(os.path.join(gesture_path, file), 'r') as f:
                        data = json.load(f)
                    # Extract motion data and timestamps
                    sequence = np.array([[d["acc_x"], d["acc_y"], d["acc_z"],
                                          d["roll"], d["pitch"], d["yaw"]] for d in data])
                    timestamps = np.array([d["timestamp"] for d in data])
                    # Compute time deltas (first delta is 0)
                    deltas = np.diff(timestamps, prepend=timestamps[0])
                    # Combine motion data with deltas
                    sequence_with_time = np.hstack((sequence, deltas.reshape(-1, 1)))
                    X.append(sequence_with_time)
                    y.append(gesture)
    return X, y


# Normalize sequences
def normalize_sequences(X):
    scaler = MinMaxScaler(feature_range=(-1, 1))
    X_flat = np.vstack(X)
    scaler.fit(X_flat)
    return [scaler.transform(seq) for seq in X], scaler


def pad_sequences_custom(X, max_len=200):
    return pad_sequences(X, maxlen=max_len, padding='post', truncating='post', dtype='float32')


# Load and prepare data
X_raw, y_raw = load_gestures()
X_normalized, scaler = normalize_sequences(X_raw)
X_padded = pad_sequences_custom(X_normalized)

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y_raw)
y_onehot = to_categorical(y_encoded)

# 2. Build LSTM model (7 features now: 6 motion + 1 delta)
model = Sequential()
model.add(LSTM(128, input_shape=(X_padded.shape[1], X_padded.shape[2]), return_sequences=False))
model.add(Dropout(0.3))
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(len(label_encoder.classes_), activation='softmax'))

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 3. Train
model.fit(X_padded, y_onehot, epochs=30, batch_size=32, validation_split=0.2)

# Save model and scaler
model.save("gesture_model.h5")
np.save("label_classes.npy", label_encoder.classes_)
with open("scaler.pkl", "wb") as f:
    import pickle

    pickle.dump(scaler, f)


# 4. Predict
def predict_gesture(new_data, model, label_encoder, scaler, max_len=200, confidence_threshold=0.9):
    sequence = np.array([[d["acc_x"], d["acc_y"], d["acc_z"],
                          d["roll"], d["pitch"], d["yaw"]] for d in new_data])
    timestamps = np.array([d["timestamp"] for d in new_data])
    deltas = np.diff(timestamps, prepend=timestamps[0])
    sequence_with_time = np.hstack((sequence, deltas.reshape(-1, 1)))

    normalized = scaler.transform(sequence_with_time)
    padded = pad_sequences_custom([normalized], max_len=max_len)

    pred = model.predict(padded, verbose=0)
    max_confidence = np.max(pred)
    if max_confidence < confidence_threshold:
        return "none"
    return label_encoder.inverse_transform([np.argmax(pred)])[0]