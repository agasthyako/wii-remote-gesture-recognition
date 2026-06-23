import os
import json
import keras_tuner as kt
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Masking, Dropout, Bidirectional
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from sklearn.model_selection import train_test_split


# Directory containing gesture data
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

# Make sure gestures_padded and labels_categorical are loaded
# For K-fold, you'd integrate the KFold logic inside the `tuner.search` loop.
# For simplicity here, I'll show with a single train/val split.
# To integrate K-fold, your `build_model` would need to take X_train_fold, y_train_fold etc.
# or more commonly, the K-fold logic wraps the tuner.search call itself.

# 1. Define your model building function that takes hyperparameters
def build_model(hp):
    model = Sequential()
    model.add(Masking(mask_value=0.0, input_shape=(None, 7)))

    # Tune number of LSTM units
    hp_units = hp.Int('units', min_value=64, max_value=96, step=16)  # Try 64, 80, 96

    # Tune recurrent_dropout
    hp_recurrent_dropout = hp.Float('recurrent_dropout', min_value=0.45, max_value=0.65,
                                    step=0.05)  # e.g., 0.45, 0.5, 0.55, 0.6, 0.65

    # Tune kernel_regularizer L2
    hp_kernel_l2 = hp.Choice('kernel_l2', values=[1e-3, 2e-3, 3e-3, 4e-3])

    # Tune recurrent_regularizer L2
    hp_recurrent_l2 = hp.Choice('recurrent_l2', values=[1e-3, 2e-3, 3e-3])

    model.add(Bidirectional(LSTM(
        units=hp_units,
        return_sequences=False,
        recurrent_dropout=hp_recurrent_dropout,
        kernel_regularizer=l2(hp_kernel_l2),
        recurrent_regularizer=l2(hp_recurrent_l2)
    )))

    # Tune standard Dropout
    hp_dropout_rate = hp.Float('dropout_rate', min_value=0.45, max_value=0.65, step=0.05)
    model.add(Dropout(rate=hp_dropout_rate))

    # Tune Dense layer L2
    hp_dense_l2 = hp.Choice('dense_l2', values=[1e-3, 2e-3, 3e-3])
    model.add(Dense(len(label_map), activation='softmax', kernel_regularizer=l2(hp_dense_l2)))

    # Tune optimizer's learning rate (or the optimizer itself)
    hp_learning_rate = hp.Choice('learning_rate', values=[1e-3])
    optimizer = tf.keras.optimizers.Adam(learning_rate=hp_learning_rate)

    model.compile(optimizer=optimizer,
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model


# 2. Instantiate a Tuner
# For Bayesian Optimization, you'd use kt.BayesianOptimization
tuner = kt.Hyperband(
    build_model,
    objective='val_accuracy',  # Objective to optimize
    max_epochs=150,  # Max epochs for each trial (Hyperband optimizes this)
    factor=3,  # Reduction factor for Hyperband
    directory='my_kt_dir',  # Directory to store results
    project_name='gesture_optimization',
    overwrite=True  # Overwrite previous results if directory exists
)

# Callbacks for tuning trials (these will apply to each model trained by the tuner)
es_tuner = EarlyStopping(monitor='val_accuracy', patience=25,
                         restore_best_weights=True)  # Patience might be lower for tuner's efficiency
reduce_lr_tuner = ReduceLROnPlateau(monitor='val_accuracy', factor=0.8, patience=7, min_lr=3e-5, verbose=0)

# 3. Start the search
# If you want K-fold within the tuner, it gets more complex.
# A common approach is to do a single validation split for the tuner's trials,
# and then use K-fold on the *best* found hyperparameters at the end.

X_train, X_val, y_train, y_val = train_test_split(gestures_padded, labels_categorical, test_size=0.2, random_state=42)

tuner.search(X_train, y_train,
             validation_data=(X_val, y_val),
             epochs=200,  # Max epochs per trial, early stopping will control
             callbacks=[es_tuner, reduce_lr_tuner])

# 4. Get the best hyperparameters and build the best model
best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
print(f"Best hyperparameters found: {best_hps.values}")

best_model = tuner.get_best_models(num_models=1)[0]

# Now you can optionally run K-fold cross-validation on this 'best_model'
# to get a robust estimate of its performance, as it was tuned on a single split.