# import matplotlib.pyplot as plt
#
#
# device = ('A100','4090', 'Intel 8358P(matlab)', 'Intel 8358P(python)')
# time = [3, 1, 38, 222]
# plt.figure(figsize=(10, 6))
# plt.bar(device, time, color="skyblue")
# plt.title('Average Time for One Point in Big Mat')
# plt.xlabel("Device")
# plt.ylabel("Time/s")
#
# plt.figure()
# device = ('A100', "TITAN xp", '4090')
# time = [0.45, 0.37, 0.14]
# plt.bar(device, time, color="skyblue")
# plt.title('Average Time for One Point in Small Mat')
# plt.xlabel("Device")
# plt.ylabel("Time/s")
# plt.show()
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 16})
# Data for Big Mat
devices_big = ('A100', 'A100 without optimization','Intel 8358P(cpu)', 'R7 5800H(cpu)')
time_big = [0.45, 1.21, 122, 208]

# Data for Small Mat
# devices_small = ('A100', 'TITAN xp', '4090')
# time_small = [0.45, 0.37, 0.14]

plt.figure(figsize=(12, 12))

# Plot for Big Mat
plt.plot(121)  # Subplot for Big Mat
bars_big = plt.bar(devices_big, time_big, color=["skyblue", "lightgreen", "orange", "lightcoral"])
plt.title('GPU VS CPU')
plt.xlabel("Device")
plt.ylabel("s/point")
plt.xticks(rotation=45)  # Rotate x-axis labels for better readability
plt.grid(axis='y', linestyle='--', alpha=0.7)  # Add horizontal gridlines

# Add labels to each bar in Big Mat
for bar, time in zip(bars_big, time_big):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f'{time}', ha='center', va='bottom')

# Plot for Small Mat
# plt.subplot(122)  # Subplot for Small Mat
# bars_small = plt.bar(devices_small, time_small, color=["skyblue", "lightgreen", "orange"])
# plt.title('Average Time for One Point in Small Mat')
# plt.xlabel("Device")
# plt.ylabel("Time/s")
# plt.xticks(rotation=45)  # Rotate x-axis labels for better readability
# plt.grid(axis='y', linestyle='--', alpha=0.7)  # Add horizontal gridlines

# Add labels to each bar in Small Mat
# for bar, time in zip(bars_small, time_small):
#     plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f'{time}', ha='center', va='bottom')

plt.tight_layout()  # Adjust layout for better spacing

# Show plots
plt.show()


