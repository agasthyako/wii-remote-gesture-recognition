import time
import hid
from collections import deque

# Constants for Wii Remote
class WiiRemoteData:
    VENDOR_ID = 0x057E
    PRODUCT_ID = 0x0306

    Hz = 95

    BTN_A = "A"
    BTN_B = "B"
    BTN_UP = "Up"
    BTN_DOWN = "Down"
    BTN_LEFT = "Left"
    BTN_RIGHT = "Right"
    BTN_MINUS = "Minus"
    BTN_PLUS = "Plus"
    BTN_1 = "1"
    BTN_2 = "2"
    BTN_HOME = "Home"

    CMD_RUMBLE_ON = {"command": [0x10, 0x01], "description": "Turn Rumble On"}
    CMD_RUMBLE_OFF = {"command": [0x10, 0x00], "description": "Turn Rumble Off"}

    CMD_LED_1 = {"command": [0x11, 0x10], "description": "Turn first LED On"}
    CMD_LED_2 = {"command": [0x11, 0x20], "description": "Turn second LED On"}
    CMD_LED_3 = {"command": [0x11, 0x40], "description": "Turn third LED On"}
    CMD_LED_4 = {"command": [0x11, 0x80], "description": "Turn fourth LED On"}

    CMD_BTN = {"command": [0x12, 0x00, 0x30], "description": "Noncontinuous data report: Core buttons"}
    CMD_BTN_ACC = {"command": [0x12, 0x00, 0x31],
                   "description": "Noncontinuous data report: Core Buttons, Accelerometer"}
    CMD_BTN_8EXT = {"command": [0x12, 0x00, 0x32],
                    "description": "Noncontinuous data report: Core Buttons, 8 Extension Bytes"}
    CMD_BTN_ACC_12IR = {"command": [0x12, 0x00, 0x33],
                        "description": "Noncontinuous data report: Core Buttons, Accelerometer, 12 IR Bytes"}
    CMD_BTN_19EXT = {"command": [0x12, 0x00, 0x34],
                     "description": "Noncontinuous data report: Core Buttons, 19 Extension Bytes"}
    CMD_BTN_ACC_16EXT = {"command": [0x12, 0x00, 0x35],
                         "description": "Noncontinuous data report: Core Buttons, Accelerometer, 16 Extension Bytes"}
    CMD_BTN_10IR_9EXT = {"command": [0x12, 0x00, 0x36],
                         "description": "Noncontinuous data report: Core Buttons, 10 IR Bytes, 9 Extension Bytes"}
    CMD_BTN_10IR_6EXT = {"command": [0x12, 0x00, 0x37],
                         "description": "Noncontinuous data report: Core Buttons, 10 IR Bytes, 6 Extension Bytes"}
    CMD_21EXT = {"command": [0x12, 0x00, 0x3d], "description": "Noncontinuous data report: 21 Extension Bytes"}

    CMD_CONT_BTN = {"command": [0x12, 0x04, 0x30], "description": "Continuous data report: Core Buttons"}
    CMD_CONT_BTN_ACC = {"command": [0x12, 0x04, 0x31],
                        "description": "Continuous data report: Core Buttons, Accelerometer"}
    CMD_CONT_BTN_8EXT = {"command": [0x12, 0x04, 0x32],
                         "description": "Continuous data report: Core Buttons, 8 Extension Bytes"}
    CMD_CONT_BTN_ACC_12IR = {"command": [0x12, 0x04, 0x33],
                             "description": "Continuous data report: Core Buttons, Accelerometer, 12 IR Bytes"}
    CMD_CONT_BTN_19EXT = {"command": [0x12, 0x04, 0x34],
                          "description": "Continuous data report: Core Buttons, 19 Extension Bytes"}
    CMD_CONT_BTN_ACC_16EXT = {"command": [0x12, 0x04, 0x35],
                              "description": "Continuous data report: Core Buttons, Accelerometer, 16 Extension Bytes"}
    CMD_CONT_BTN_10IR_9EXT = {"command": [0x12, 0x04, 0x36],
                              "description": "Continuous data report: Core Buttons, 10 IR Bytes, 9 Extension Bytes"}
    CMD_CONT_BTN_10IR_6EXT = {"command": [0x12, 0x04, 0x37],
                              "description": "Continuous data report: Core Buttons, 10 IR Bytes, 6 Extension Bytes"}
    CMD_CONT_21EXT = {"command": [0x12, 0x04, 0x3d], "description": "Continuous data report: 21 Extension Bytes"}

    CMD_REQUEST_STATUS = {"command": [0x15, 0x00], "description": "Request Status Report"}

    MAX_RUMBLE_TIME = 0.5

class WiiRemoteManager:
    def __init__(self):
        self.device = None
        self.wd = WiiRemoteData()

        self.is_collecting_data = True

        # Zero values (calibrate when the Wii Remote is still)
        self.yaw_zero = 0x1F7F
        self.roll_zero = 0x1F7F
        self.pitch_zero = 0x1F7F

        self.x0 = 1
        self.y0 = 1
        self.z0 = 1

        self.x_scale = 1
        self.y_scale = 1
        self.z_scale = 1

    # Function to open the Wii Remote
    def open_wii_remote(self):
        self.device = hid.device()
        try:
            self.device.open(self.wd.VENDOR_ID, self.wd.PRODUCT_ID)
        except IOError as e:
            print("Failed to connect to Wii Remote.")
            self.device = None
        return self.device

    # Returns true if wii remote was connected
    def is_wii_remote_connected(self):
        return self.device is not None

    # Directly write commands to the Wii Remote
    def raw_write_to_remote(self, command_array: list, cmd_err_descr="No command specified"):
        try:
            if self.device:
                self.device.write(command_array)
        except IOError as e:
            print("Failed command: " + cmd_err_descr + " Raw Command: " + str(command_array))

    # Write to report using a preset dictionary from WiiRemoteData class
    def write_to_remote(self, command_dict: dict):
        try:
            if self.device:
                self.device.write(command_dict.get("command"))
        except IOError as e:
            print("Failed command: " + command_dict.get("description") + " Raw Command: " + str(
                command_dict.get("command")))

    # Reads the data sent from the Wii Remote
    def read_data(self):

        if self.device:
            try:
                data = self.device.read(256)
                d = {"timestamp" : time.time()}

                # Raw data in hex format from the Wii Remote
                hex_data = []
                if data: hex_data = [int("0x{:02X}".format(byte), 16) for byte in data]

                # The first byte (stored in hex_data[0]) signifies the data report mode

                d["report_mode"] = hex_data[0]
                d["buttons"] = self.extract_pressed_buttons(hex_data)
                if hex_data[0] in [0x31, 0x33, 0x35, 0x37]:
                    d["raw_acc_x"],d["raw_acc_y"],d["raw_acc_z"],d["acc_x"],d["acc_y"],d["acc_z"] = self.convert_acceleration_data(hex_data)
                if hex_data[0] in [0x35]:
                    d["roll"], d["pitch"], d["yaw"] = self.convert_motion_plus_data(hex_data)

                return d

            except IOError as e:
                print("Failed to read from Wii Remote.")

        return None

    def read_raw_data(self):
        if self.device:
            try:
                data = self.device.read(256)
                # Raw data in hex format from the Wii Remote
                hex_data = []
                if data: hex_data = [int("0x{:02X}".format(byte), 16) for byte in data]

                return hex_data

            except IOError as e:
                print("Failed to read from Wii Remote.")

        return None

    # Closes the Wii Remote
    def close(self):
        if self.device:
            self.write_to_remote(self.wd.CMD_BTN)
            print("Program Terminated")
        else:   
            print("No Wii Remote connection to close.")

    # Function to enable rumbling for a set time, Capped at 1 sec
    def rumble(self, rumble_time, override_rumble_cap = False):
        self.write_to_remote(self.wd.CMD_RUMBLE_ON)
        if override_rumble_cap is False:
            time.sleep(rumble_time if isinstance(rumble_time, float) and rumble_time < self.wd.MAX_RUMBLE_TIME else self.wd.MAX_RUMBLE_TIME)
        else:
            time.sleep(rumble_time if isinstance(rumble_time, float) else self.wd.MAX_RUMBLE_TIME)
        self.write_to_remote(self.wd.CMD_RUMBLE_OFF)

    def request_status(self):
        self.write_to_remote(self.wd.CMD_REQUEST_STATUS)
        return self.read_data()

    # Converts raw data into button presses
    def extract_pressed_buttons(self, hex_data):
        # Implement the logic to extract the pressed buttons from the data received from the pipe
        pressed_buttons = []

        if hex_data[1] & 0x10: pressed_buttons.append(self.wd.BTN_PLUS)
        if hex_data[1] & 0x08: pressed_buttons.append(self.wd.BTN_UP)
        if hex_data[1] & 0x04: pressed_buttons.append(self.wd.BTN_DOWN)
        if hex_data[1] & 0x02: pressed_buttons.append(self.wd.BTN_RIGHT)
        if hex_data[1] & 0x01: pressed_buttons.append(self.wd.BTN_LEFT)

        if hex_data[2] & 0x10: pressed_buttons.append(self.wd.BTN_MINUS)
        if hex_data[2] & 0x08: pressed_buttons.append(self.wd.BTN_A)
        if hex_data[2] & 0x04: pressed_buttons.append(self.wd.BTN_B)
        if hex_data[2] & 0x02: pressed_buttons.append(self.wd.BTN_1)
        if hex_data[2] & 0x01: pressed_buttons.append(self.wd.BTN_2)
        if hex_data[2] & 0x80: pressed_buttons.append(self.wd.BTN_HOME)

        return pressed_buttons

    # Function to write data to the Wii Remote
    def write_data(self, address, data):
        report_id = 0x16
        write_cmd = [report_id, 0x04, (address >> 16) & 0xFF, (address >> 8) & 0xFF, address & 0xFF, len(data)] + data
        self.device.write(write_cmd)

    # Function to initialize the Motion Plus
    def initialize_motion_plus(self):
        # Write 0x55 to 0xA600F0 to initialize the Motion Plus
        self.write_data(0xA600F0, [0x55])
        time.sleep(0.1)

    # Function to activate the Motion Plus
    def activate_motion_plus(self):
        # Write 0x04 to 0xA600FE to activate the Motion Plus
        self.write_data(0xA600FE, [0x04])
        time.sleep(0.1)

    # Function to deactivate the Motion Plus
    def deactivate_motion_plus(self):
        # Write 0x55 to 0xA400F0 to deactivate the Motion Plus and activate the Nunchuk or other extension
        self.write_data(0xA400F0, [0x55])
        self.write_to_remote(self.wd.CMD_BTN_ACC)
        time.sleep(0.1)

    def set_gyro_zeros(self, yaw_zero, roll_zero, pitch_zero):
        self.yaw_zero = yaw_zero
        self.roll_zero = roll_zero
        self.pitch_zero = pitch_zero

    def convert_motion_plus_data(self, data):
        # Assuming data is a list of 6 bytes read from the Wii Motion Plus
        if len(data) != 22:
            error_msg = "Data given was " + str(len(data)) + " bytes. Expected 22 bytes."
            raise ValueError(error_msg)

        # Extract raw values
        yaw_speed = (data[6 + 3] & 0xFC) << 6 | data[6 + 0]
        roll_speed = (data[6 + 4] & 0xFC) << 6 | data[6 + 1]
        pitch_speed = (data[6 + 5] & 0xFC) << 6 | data[6 + 2]

        # Extract slow mode bits
        yaw_slow = (data[6 + 3] >> 1) & 0x01
        roll_slow = (data[6 + 4] >> 1) & 0x01
        pitch_slow = data[6 + 3] & 0x01

        # Calibrate
        yaw_speed -= self.yaw_zero
        roll_speed -= self.roll_zero
        pitch_speed -= self.pitch_zero

        # Conversion constants
        deg_per_sec_per_unit = 13.768  # 8192 / 595

        # Convert to degrees per second
        yaw_deg_per_sec = yaw_speed / deg_per_sec_per_unit
        roll_deg_per_sec = roll_speed / deg_per_sec_per_unit
        pitch_deg_per_sec = pitch_speed / deg_per_sec_per_unit

        # Adjust for slow mode
        if yaw_slow == 0:
            yaw_deg_per_sec *= (2000 / 440)
        if roll_slow == 0:
            roll_deg_per_sec *= (2000 / 440)
        if pitch_slow == 0:
            pitch_deg_per_sec *= (2000 / 440)

        return roll_deg_per_sec, pitch_deg_per_sec, yaw_deg_per_sec

    def set_acc_zeros(self, x0, y0, z0, x_scale, y_scale, z_scale):
        self.x0 = x0
        self.y0 = y0
        self.z0 = z0

        self.x_scale = x_scale
        self.y_scale = y_scale
        self.z_scale = z_scale

    def convert_acceleration_data(self, data):
        if len(data) != 22:
            error_msg = "Data given was " + str(len(data)) + " bytes. Expected 22 bytes."
            raise ValueError(error_msg)

        # Extract the raw accelerometer values
        x_raw = (data[3] << 2) | ((data[1] >> 5) & 0x03)  # X<1:0> in bits 5, 6 of byte 0
        y_raw = (data[4] << 1) | ((data[2] >> 4) & 0x01)  # Y<1> in bit 5 of byte 1
        z_raw = (data[5] << 1) | ((data[2] >> 6) & 0x01)  # Z<1> in bit 6 of byte 1

        x = (x_raw - self.x0) / self.x_scale
        y = (y_raw - self.y0) / self.y_scale
        z = (z_raw - self.z0) / self.z_scale

        return x_raw, y_raw, z_raw, x, y, z
