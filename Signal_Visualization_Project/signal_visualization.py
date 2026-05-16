"""
Signal Visualization Using Python

A compact electrical and computer engineering (ECE) mini-project that generates
and displays fundamental signals: sine, cosine, and square waves.

This script uses NumPy for numerical operations, Matplotlib for plotting, and
SciPy for generating the square wave. The goal is to create a professional
visualization suitable for a portfolio or resume project presentation.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# ---------------------------
# Signal Parameters
# ---------------------------
amplitude = 1.0          # Amplitude of each signal
frequency = 5.0          # Frequency in Hertz (cycles per second)
sampling_rate = 500      # Number of samples per second
duration = 1.0           # Duration of the signal in seconds

# Time vector for signal generation
# We use a fine sampling grid for smooth plotting.
time = np.linspace(0, duration, int(sampling_rate * duration), endpoint=False)

# Generate the three different signals
sine_wave = amplitude * np.sin(2 * np.pi * frequency * time)
cosine_wave = amplitude * np.cos(2 * np.pi * frequency * time)
square_wave = amplitude * signal.square(2 * np.pi * frequency * time)

# ---------------------------
# Plotting using matplotlib.subplot()
# ---------------------------
plt.figure(figsize=(12, 10))  # Professional figure size for clear visuals

# Sine wave subplot
plt.subplot(3, 1, 1)
plt.plot(time, sine_wave, color='tab:blue', linewidth=2)
plt.title('Sine Wave Signal')
plt.xlabel('Time (seconds)')
plt.ylabel('Amplitude')
plt.grid(True)

# Cosine wave subplot
plt.subplot(3, 1, 2)
plt.plot(time, cosine_wave, color='tab:orange', linewidth=2)
plt.title('Cosine Wave Signal')
plt.xlabel('Time (seconds)')
plt.ylabel('Amplitude')
plt.grid(True)

# Square wave subplot
plt.subplot(3, 1, 3)
plt.plot(time, square_wave, color='tab:green', linewidth=2)
plt.title('Square Wave Signal')
plt.xlabel('Time (seconds)')
plt.ylabel('Amplitude')
plt.grid(True)

# Improve layout so each subplot has enough space
plt.tight_layout()

# Display all plots in one window
plt.show()

# Confirmation message for successful execution
print('Signal Visualization Project Executed Successfully')

# ---------------------------
# Explanation Section (Comments)
# ---------------------------
# What is a signal?
# A signal is a time-varying physical quantity that conveys information.
# In electronics and communications, signals often represent voltage or current
# variations that carry data, sound, images, or control commands.
#
# Importance of signal visualization in ECE:
# Visualizing signals helps engineers understand waveform behavior, detect
# distortion or noise, and verify that circuits and digital systems operate as
# expected. It is essential for debugging, design validation, and learning.
#
# Applications in communication and DSP:
# - Communication systems use sinusoidal carriers, modulated signals, and square
#   pulses for data transmission.
# - Digital Signal Processing (DSP) analyzes and manipulates waveforms to filter,
#   compress, or extract information from audio, image, and sensor data.