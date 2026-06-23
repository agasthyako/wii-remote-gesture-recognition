import time
import numpy as np

import json
import socket
from ahrs.filters import Madgwick
import struct
import os
from collections import deque, defaultdict

from wii_remote_manager import WiiRemoteData
from wii_remote_manager import WiiRemoteManager

from scipy.spatial.transform import Rotation as R

shouldCalibrate = False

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
        self.data = {}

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
        self.data = self.wii.read_data()

def normalize_quaternion(rotation):
    # Get quaternion components
    quat = rotation.as_quat()
    # Compute magnitude
    magnitude = np.sqrt(np.sum(quat ** 2))
    if magnitude > 0:  # Avoid division by zero
        quat = quat / magnitude
    return R.from_quat(quat)

# Function to estimate initial quaternion from accel
def quaternion_from_accelerometer(accel):
    # Normalize accel vector
    accel = np.array(accel)
    accel_magnitude = np.sqrt(np.sum(accel ** 2))
    if accel_magnitude < 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0])  # Default if no signal
    accel = accel / accel_magnitude

    # Godot gravity direction (down) in model frame should align with accel
    gravity_ref = np.array([0, -1, 0])  # Model’s -Y

    # Axis and angle between gravity_ref and measured accel
    axis = np.cross(gravity_ref, accel)
    axis_magnitude = np.sqrt(np.sum(axis ** 2))
    if axis_magnitude < 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0])  # No rotation needed
    axis = axis / axis_magnitude
    angle = np.arccos(np.dot(gravity_ref, accel))

    # Quaternion from axis-angle (w, x, y, z for ahrs)
    w = np.cos(angle / 2)
    sin_half = np.sin(angle / 2)
    x, y, z = axis * sin_half
    return np.array([w, x, y, z])

# Initialize Madgwick filter
FPS = 120
madgwick = Madgwick(frequency=FPS, gain=0.1)  # Beta gain tunes correction strength
q = np.array([1.0, 0.0, 0.0, 0.0])  # Initial quaternion [w, x, y, z]

if __name__ == "__main__":
    main = Main()
    # Set up the wii remote and calibrate it
    main.start_up_remote()
    if (shouldCalibrate):
        main.calibrate_wii_motion_plus()
        main.calibrate_wii_acceleration()
    else:
        main.calibrate_from_previous_data()
    # Gesture recording
    recorder = WiiGestureRecorder(main.wii)

    # Get initial accel reading
    print("Hold Wii Remote in starting position in a sec...")
    accel_data = np.array([])
    time.sleep(1)
    recorder.update()
    if recorder.data.get("report_mode") == 53:
        accel_data = np.array([
            recorder.data.get("acc_x", 0.0),
            recorder.data.get("acc_y", 0.0),
            recorder.data.get("acc_z", 0.0)
        ])
    accel = np.array([accel_data[0], accel_data[1], accel_data[2]])  # [Z, -Y, X]
    initial_q = quaternion_from_accelerometer(accel)
    print("Initial accel (mapped):", accel)
    print("Initial quat (wxyz):", initial_q)

    # Constants
    last_time = time.time()
    interval = 1.0/FPS
    q = initial_q
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    current_quat = R.from_quat([0, 0, 0, 1])

    try:
        while True:
            # Game Loop
            current_time = time.time()
            if current_time - last_time >= interval:
                delta_time = current_time - last_time
                last_time = current_time

                if recorder.data.get("report_mode") == 53:
                    # Get gyro data
                    gyro_data = np.array([
                        recorder.data["pitch"],
                        recorder.data["roll"],
                        recorder.data["yaw"]
                    ])
                    gyro_rad = np.deg2rad(gyro_data)
                    # Accel data
                    accel_data = np.array([
                        recorder.data["acc_x"],
                        recorder.data["acc_y"],
                        recorder.data["acc_z"]
                    ])
                    accel = np.array([accel_data[0], accel_data[1], accel_data[2]])

                    q = madgwick.updateIMU(q, gyr = gyro_rad, acc=accel)
                    current_quat = R.from_quat([q[1], q[2], q[3], q[0]])
                    # # Gyro update
                    # delta_rotation = R.from_rotvec(gyro_rad * delta_time)
                    # current_quat = current_quat * delta_rotation
                    #
                    # # Accel correction
                    # accel_correction = get_accelerometer_correction(accel_data, current_quat)
                    # current_quat = current_quat * accel_correction
                    #
                    # # Normalize to prevent drifting
                    # current_quat = normalize_quaternion(current_quat)

                    # Debug
                    # print("Gyro (rad/s):", gyro_rad)
                    # print("Accel (mapped):", accel)
                    # print("Quat (xyzw):", current_quat.as_quat())
                    # Pack and send quaternion
                    data_quat = struct.pack("ffff", *current_quat.as_quat())
                    server_socket.sendto(data_quat, (SERVER_IP, SERVER_PORT))
                recorder.update()


    except KeyboardInterrupt:
        print("Exiting...")

    if server_socket:
        server_socket.close()