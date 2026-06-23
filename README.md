---

# Wii Remote Machine Learning Gesture Recognition

An end-to-end Python pipeline that transforms a physical **Nintendo Wii Remote (with Motion Plus)** into a real-time gesture controller. The system processes raw IMU data (accelerometer and gyroscope) to either record training datasets or run real-time inference via a trained Keras deep learning model, broadcasting results over UDP.

---

## Features

1. **Dual Operation Modes:** Seamlessly toggle between **Data Collection** mode (saving labeled gestures to JSON) and **Inference** mode (live model predictions).
3. **IMU Data Calibration:** Built-in routine to calculate zero-offsets for the gyroscope and 3-axis accelerometer.
4. **LSTM-Ready Preprocessing:** Automatically extracts `acc_x`, `acc_y`, `acc_z`, `roll`, `pitch`, `yaw`, and computed `delta_time` sequences, using sequence padding for consistent model inputs.
5. **Network Broadcasting:** Streams raw sensor telemetry or recognized gestures over UDP sockets (`127.0.0.1:4242`) to feed external applications (e.g., games, UI engines).
6. **Pre-trained Gestures:** Ready to recognize 9 discrete motions out-of-the-box:
`bolt`, `circle`, `m`, `swipedown`, `swipeleft`, `swiperight`, `swipeup`, `trash`, `z`.

---

## Project Structure

```text
├── main.py                       # Core runtime script (orchestrates calibration, recording, and inference)
├── wii_remote_manager.py         # Hardware interface wrapper handling HID communication
├── gesture_model_kfold_aug_last.keras  # Pre-trained Keras model file
├── ML.py                         # Model architecture setup and training script
├── gesturesLegacy/               # Local directory where recorded JSON gestures are stored
└── README.md                     # Project documentation
# All other files are other test ML models and helper files for incomplete features.
# (Can ignore these files)

```

---

## Prerequisites & Installation

### 1. Hardware Requirements

* A Nintendo Wii Remote with **Wii Motion Plus** integrated or attached.
* A Bluetooth receiver compatible with your host machine to pair the remote.

### 2. Software Setup

Ensure you have Python 3.8+ installed. Install the required dependencies:

```bash
pip install numpy tensorflow
```

*(NOTE: also requires this [HID library](https://github.com/libusb/hidapi) used by `wii_remote_manager.py` to communicate with the remote).*

---

## Configuration & Calibration

Before launching, check the parameters at the top of `main.py`:

* **`shouldCalibrate = False`**: Set to `True` if running the project for the first time or on a new surface. This initiates an interactive command-line guide to balance the IMU sensors across multiple physical orientations. If `False`, it uses hardcoded zero-point constants.
* **`testing_data = True`**:
* `True`: **Live Inference Mode** (Uses the `.keras` model to predict gestures in real time).
* `False`: **Data Collection Mode** (Prompts you to name and save gestures to disk).



---

## How to Use

Run the master script to start the loop:

```bash
python main.py

```

1. **Connect Remote:** Hardware Initialization.
The script establishes a connection to the Wii Remote, flashes LED 4 to confirm synchronization, and activates the Motion Plus gyroscope extension.


2. **Record a Gesture:** Hold to Capture.
Hold down the **B Button (Trigger)** on the back of the Wii Remote and physically perform your gesture.


3. **Release Button:** Processing Lifecycle.
Release the **B Button** to finish recording. The script automatically catches the data sequence boundary.


### Depending on your `testing_data` mode:

#### If `testing_data = False` (Data Collection)

The console will pause and ask you to label the gesture:

```text
Stopped recording. Gesture with 142 data points recorded.
Enter label for this gesture: circle
Gesture saved to gesturesLegacy/circle/gesture_1711234567.json
15 gestures in this folder currently.

```

#### If `testing_data = True` (Live Predictions)

The system pads the sequence, feeds it to `gesture_model_kfold_aug_last.keras`, and enforces an **85% confidence threshold**:

```text
Gesture circle with 94.2% confidence.

```

Valid gestures are instantly serialized and sent via UDP socket to `127.0.0.1:4242`.

---

## Machine Learning Details

The pipeline uses an array of time-series data streams:


$$\mathbf{X} = [ \text{acc}_x, \text{acc}_y, \text{acc}_z, \text{roll}, \text{pitch}, \text{yaw}, \Delta t ]$$

* **Preprocessing:** Sequence lengths vary naturally based on how fast you move. The `preprocess_data` function normalizes timelines against a relative zero timestamp ($\Delta t$) and applies post-padding (`pad_sequences`) to align shapes safely before passing arrays to the neural network.
* **Model Customization:** The model training architectures, data augmentation steps, and K-Fold cross-validation loops are fully configurable in the provided `ML.py` file.
