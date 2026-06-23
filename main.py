import time
import numpy as np

import json
import socket
import os
from collections import deque, defaultdict

# Suppress TensorFlow INFO and WARNING messages
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
# Disable oneDNN optimizations (if desired)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from wii_remote_manager import WiiRemoteData
from wii_remote_manager import WiiRemoteManager

shouldCalibrate = False
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

SERVER_IP ="127.0.0.1"
SERVER_PORT = 4242

class Main:
    def __init__(self):
        self.wii = WiiRemoteManager()
        self.wd = WiiRemoteData()
        self.pressed_buttons = []
        self.data = []

        self.yaw_zero = 7957.929
        self.roll_zero = 7832.890
        self.pitch_zero = 8009.835
        self.x0 = 497.704
        self.y0 = 250.218
        self.z0 = 252.046
        self.x1 = 99.331
        self.y1 = 51.740
        self.z1 = 48.455

    def calibrate_from_previous_data(self):
        self.wii.set_gyro_zeros(self.yaw_zero, self.roll_zero, self.pitch_zero)
        self.wii.set_acc_zeros(self.x0, self.y0, self.z0, self.x1, self.y1, self.z1)

    def start_up_remote(self):
        self.wii.open_wii_remote()
        self.wii.write_to_remote(self.wd.CMD_LED_4)
        self.wii.initialize_motion_plus()
        self.wii.activate_motion_plus()
        self.wii.write_to_remote(self.wd.CMD_CONT_BTN_ACC_16EXT)

    def close_remote(self):
        self.wii.deactivate_motion_plus()
        self.wii.close()

    def calibrate_wii_motion_plus(self):
        """
        Calibrates the Wii Motion Plus by collecting data over 3 seconds
        and averaging the values to find the zero values for yaw, pitch, and roll.

        Args:
            hid_device: The HID device interface to the Wii Remote.

        Returns:
            A dictionary containing the zero values for yaw, pitch, and roll.
        """

        calibration_duration = 2  # seconds
        print(f"Calibrating Wii Motion Plus... Please place the Wii Remote on a desk still for {calibration_duration} seconds and press Enter to continue")
        input()  # Wait for the user to position the Wii Remote and press Enter

        sample_rate = 100  # samples per second
        total_samples = calibration_duration * sample_rate

        yaw_values = []
        pitch_values = []
        roll_values = []

        start_time = time.time()

        while time.time() - start_time < calibration_duration:
            # Read data from the Wii Motion Plus
            gyro_data = self.wii.read_raw_data()[6:12]
            # Extract yaw, pitch, and roll values from the data
            yaw_speed = (gyro_data[3] & 0xFC) << 6 | gyro_data[0]
            pitch_speed = (gyro_data[5] & 0xFC) << 6 | gyro_data[2]
            roll_speed = (gyro_data[4] & 0xFC) << 6 | gyro_data[1]

            yaw_values.append(yaw_speed)
            pitch_values.append(pitch_speed)
            roll_values.append(roll_speed)

            time.sleep(1 / sample_rate)

        yaw_zero = np.mean(yaw_values)
        pitch_zero = np.mean(pitch_values)
        roll_zero = np.mean(roll_values)

        print("Wii Motion Plus Calibration Complete.")

        self.wii.set_gyro_zeros(yaw_zero, roll_zero, pitch_zero)

    def calibrate_wii_acceleration(self):
        print("Calibrating the Wii... Please follow the instructions on screen.")

        x1, y1, z1 = self.collect_data("horizontal with the A button facing up")
        x2, y2, z2 = self.collect_data("IR sensor down on the table so the expansion port is facing up")
        x3, y3, z3 = self.collect_data("laying on its side so the left side is facing up")

        x0 = (x1 + x2) / 2
        y0 = (y1 + y3) / 2
        z0 = (z2 + z3) / 2

        print("\nCalibration Complete.")

        self.wii.set_acc_zeros(x0, y0, z0, x3 - x0, y2 - y0, z1 - z0)

    def collect_data(self, position_name):
        print(f"Place the Wii Remote {position_name} and press Enter to continue.")
        input()  # Wait for the user to position the Wii Remote and press Enter
        print(f"Collecting data for {position_name}...")
        acc_data = []
        start_time = time.time()
        while time.time() - start_time < 2:  # Collect data for 5 seconds
            temp = self.wii.read_data()

            acc_data.append(  (temp.get("raw_acc_x"), temp.get("raw_acc_y"), temp.get("raw_acc_z"))  )

        x_total, y_total, z_total = 0, 0, 0
        for x, y, z in acc_data:
            x_total += x
            y_total += y
            z_total += z

        return x_total / len(acc_data), y_total / len(acc_data), z_total / len(acc_data)

class WiiGestureRecorder:
    def __init__(self, wii):
        self.wii = wii
        self.recording = False
        self.current_gesture = []
        self.gestures = defaultdict(list)  # Organize gesturesLegacy by label
        self.data_buffer = deque(maxlen=500)  # To store the latest 500 data points

    def start_recording(self):
        if not self.recording:
            self.recording = True
            self.current_gesture = []
            print("Started recording gesture.")

    def stop_recording(self):
        self.recording = False
        if self.current_gesture:
            print(f"Stopped recording. Gesture with {len(self.current_gesture)} data points recorded.")
            return True
        else:
            print("No data recorded. Gesture not saved.")
            return False

    def save_gesture(self, label):
        if self.current_gesture:
            # Preprocess data into ML-ready format
            preprocessed_gesture = [
                {
                    "timestamp": d["timestamp"],
                    "acc_x": d["acc_x"], "acc_y": d["acc_y"], "acc_z": d["acc_z"],
                    "roll": d["roll"], "pitch": d["pitch"], "yaw": d["yaw"]
                } for d in self.current_gesture
            ]
            self.gestures[label].append(preprocessed_gesture)

            # Save gesture immediately to a file
            self.save_gesture_to_folder(label, preprocessed_gesture)

            print(f"Gesture saved under label '{label}'.")

    def save_gesture_to_folder(self, label, gesture):
        # Ensure the gesturesLegacy directory and label subdirectory exist
        os.makedirs(f"gesturesLegacy/{label}", exist_ok=True)

        # Save the gesture as a JSON file
        gesture_file = f"gesturesLegacy/{label}/gesture_{int(time.time())}.json"
        with open(gesture_file, 'w') as f:
            json.dump(gesture, f, indent=4)
        print(f"Gesture saved to {gesture_file}.")

    def save_gestures(self, filename):
        with open(filename, 'w') as f:
            json.dump(self.gestures, f, indent=4)
        print(f"Saved gestures with {len(self.gestures)} labels to {filename}.")

    def load_gestures(self, filename):
        with open(filename, 'r') as f:
            self.gestures = json.load(f)
        print(f"Loaded gestures with {len(self.gestures)} labels from {filename}.")

    def update(self):
        # Read data from the Wii remote
        data = self.wii.read_data()
        self.data_buffer.append(data)

        # If recording, append the data to the current gesture
        if self.recording:
            self.current_gesture.append(data)

model = load_model("gesture_model_kfold_aug_last.keras")

def count_files_in_folder(folder_path):
    return len([file for file in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, file))])

def preprocess_data(data):
    """
    Preprocess the raw motion data for prediction.

    Args:
        data (list): Raw motion data from the Wii Remote.
    Returns:
        np.array: Preprocessed and padded motion data.
    """
    # Initialize raw data sequence
    raw_data = []

    # Extract features (accelerometer, gyroscope, and delta_time)
    gesture_sequence = []

    for i, entry in enumerate(data):
        delta_time = data[i]["timestamp"] - data[0]["timestamp"]

        gesture_sequence.append([
            entry["acc_x"],  # Accelerometer X
            entry["acc_y"],  # Accelerometer Y
            entry["acc_z"],  # Accelerometer Z
            entry["roll"],  # Gyroscope Roll
            entry["pitch"],  # Gyroscope Pitch
            entry["yaw"],  # Gyroscope Yaw
            delta_time  # Time difference (delta_time)
        ])
    raw_data.append(gesture_sequence)

    # Pad sequences to ensure consistent input shape
    padded_data = pad_sequences(raw_data, dtype="float32", padding="post")

    return padded_data

if __name__ == "__main__":
    main = Main()
    # Set up the wii remote and calibrate it
    main.start_up_remote()
    if (shouldCalibrate):
        main.calibrate_wii_motion_plus()
        main.calibrate_wii_acceleration()
    else:
        main.calibrate_from_previous_data()
    # Start the data collection thread
    #data_thread = threading.Thread(target=log_data, args=(main.wii,), daemon=True).start()
    # Gesture recording
    recorder = WiiGestureRecorder(main.wii)

    FPS = 100
    last_time = time.time()
    interval = 1/FPS
    num_sequences_saved = 0
    num_sequences_total = 0
    testing_data = True
    gesture_names = ["bolt", "circle", "m", "swipedown", "swipeleft", "swiperight", "swipeup", "trash", "z"]
    if testing_data:
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    try:
        while True:
            # Game Loop
            current_time = time.time()
            if current_time - last_time >= interval:
                last_time = current_time
                if testing_data:
                    print(main.wii.read_data())
                    wii_data_json = json.dumps(main.wii.read_data())
                    server_socket.sendto(wii_data_json.encode() , (SERVER_IP, SERVER_PORT))

                if main.wd.BTN_B in main.wii.read_data()["buttons"]:
                    recorder.start_recording()
                elif recorder.recording:
                    if recorder.stop_recording():

                        if not testing_data:
                            label = input("Enter label for this gesture: ").strip()
                            recorder.save_gesture(label)
                            num_sequences_total = count_files_in_folder(f"gesturesLegacy/{label}")
                            num_sequences_saved+=1
                            print(f"{num_sequences_total} gestures in this folder currently.\n\n")

                        else:
                            processed_data = preprocess_data(recorder.current_gesture)
                            gesture_prediction = model.predict(processed_data)

                            predicted_gesture = np.argmax(gesture_prediction, axis=1)
                            if gesture_prediction[0][predicted_gesture] < 0.85 or predicted_gesture == 7:
                                print(f"Gesture Not Recognized. Gesture {gesture_names[predicted_gesture[0]]} with {gesture_prediction[0][predicted_gesture[0]]/1 * 100}% confidence.")
                            else:
                                print(f"Gesture {gesture_names[predicted_gesture[0]]} with {gesture_prediction[0][predicted_gesture[0]]/1 * 100}% confidence.")
                                server_socket.sendto(gesture_names[predicted_gesture[0]].encode('utf-8'), (SERVER_IP, SERVER_PORT))

                recorder.update()
    except KeyboardInterrupt:
        print("Exiting...")
    if server_socket:
        server_socket.close()
    if not testing_data:
        print(f"{num_sequences_saved} number of sequences recorded in this session.")