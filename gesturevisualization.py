import os
import json
import matplotlib.pyplot as plt

# Directory containing gesture data
DATA_DIR = "gesturesLegacy"

# Define a consistent color palette for each sensor
SENSOR_COLORS = {
    "acc_x": "blue",
    "acc_y": "red",
    "acc_z": "green",
    "roll": "red",
    "pitch": "purple",
    "yaw": "orange"
}


# Function to load and plot data
def visualize_accel_gyro_side_by_side(data_dir, graph_order=None):
    """
    Visualize accelerometer and gyroscopic data side by side for each gesture with customizable graph order.

    Args:
        data_dir (str): Path to the directory containing gesture data.
        graph_order (list): List of gesture names specifying the order of graphs from top to bottom.
    """
    # Get the list of gesture names from the directory
    gesture_names = [gesture_name for gesture_name in os.listdir(data_dir) if
                     os.path.isdir(os.path.join(data_dir, gesture_name))]
    if not gesture_names:
        print(f"No gestures found in directory: {data_dir}")
        return

    print(f"Gestures found: {gesture_names}")

    # Reorder gestures based on the graph_order parameter
    if graph_order:
        # Include gestures in the specified order first
        ordered_gestures = [gesture for gesture in graph_order if gesture in gesture_names]
        # Add remaining gestures that were not specified in the order
        remaining_gestures = [gesture for gesture in gesture_names if gesture not in graph_order]
        gesture_names = ordered_gestures + remaining_gestures

    print(f"Final graph order: {gesture_names}")
    num_gestures = len(gesture_names)

    # Create a figure with two columns (one for accelerometer, one for gyroscopic data)
    fig, axes = plt.subplots(nrows=num_gestures, ncols=2, figsize=(16, 6 * num_gestures), sharex=False)
    if num_gestures == 1:
        axes = [axes]  # Ensure axes is a list even for a single subplot

    for i, gesture_name in enumerate(gesture_names):
        gesture_path = os.path.join(data_dir, gesture_name)

        # Axes for accelerometer and gyroscopic data
        ax_accel = axes[i][0]
        ax_gyro = axes[i][1]

        ax_accel.set_title(f"Accelerometer Data: {gesture_name}", fontsize=14)
        ax_accel.set_xlabel("Time (s)", fontsize=12)
        ax_accel.set_ylabel("Accelerometer Values", fontsize=12)
        ax_gyro.set_title(f"Gyroscopic Data: {gesture_name}", fontsize=14)
        ax_gyro.set_xlabel("Time (s)", fontsize=12)
        ax_gyro.set_ylabel("Gyroscopic Values", fontsize=12)

        for file in os.listdir(gesture_path):
            file_path = os.path.join(gesture_path, file)
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)

                # Extract time and sensor data
                timestamps = [entry["timestamp"] for entry in data]
                time_deltas = [t - timestamps[0] for t in timestamps]  # Convert to relative time

                # Prepare data for accelerometer and gyroscopic sensors
                accel_data = {
                    "acc_x": [entry["acc_x"] for entry in data],
                    "acc_y": [entry["acc_y"] for entry in data],
                    "acc_z": [entry["acc_z"] for entry in data],
                }
                gyro_data = {
                    "roll": [entry["roll"] for entry in data],
                    "pitch": [entry["pitch"] for entry in data],
                    "yaw": [entry["yaw"] for entry in data],
                }

                # Plot accelerometer data
                for sensor, values in accel_data.items():
                    ax_accel.plot(time_deltas, values, color=SENSOR_COLORS[sensor],
                                  label=sensor if sensor not in ax_accel.get_legend_handles_labels()[1] else "",
                                  alpha=0.7, linewidth=0.8)

                # Plot gyroscopic data
                for sensor, values in gyro_data.items():
                    ax_gyro.plot(time_deltas, values, color=SENSOR_COLORS[sensor],
                                 label=sensor if sensor not in ax_gyro.get_legend_handles_labels()[1] else "",
                                 alpha=0.7, linewidth=0.8)

            except Exception as e:
                print(f"Error processing file {file_path}: {e}")
                continue

        # Add legends and gridlines
        ax_accel.legend(loc="upper right", fontsize=10)
        ax_accel.grid(True, linestyle="--", alpha=0.6)
        ax_gyro.legend(loc="upper right", fontsize=10)
        ax_gyro.grid(True, linestyle="--", alpha=0.6)

    # Adjust layout to ensure no overlap
    plt.tight_layout()
    plt.show()


# Example Usage
# Define the desired graph order
desired_order = ["circle", "bolt", "m", "z", "swipedown", "swipeup", "swiperight", "swipeleft", "trash"]

# Visualize accelerometer and gyroscopic data side by side for each gesture
visualize_accel_gyro_side_by_side(DATA_DIR, graph_order=desired_order)