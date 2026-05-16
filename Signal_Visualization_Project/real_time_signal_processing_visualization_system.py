"""
Real-Time Signal Processing and Visualization System

A professional electrical and computer engineering mini-project that combines
real-time waveform visualization, FFT analysis, modulation, noise filtering,
and signal processing in a modern Tkinter GUI.

This application supports sine, cosine, square, AM, and FM signals. Users can
control amplitude, frequency, and noise level, and observe the original,
noisy, and filtered signals along with the frequency spectrum.
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy import signal
import tkinter as tk
from tkinter import ttk, messagebox

# Use a dark Matplotlib theme for a professional look
plt.style.use('dark_background')


def generate_waveform(signal_type, amplitude, frequency, noise_level, duration=1.0, sampling_rate=2000):
    """Generate the selected waveform and add noise."""
    t = np.linspace(0, duration, int(sampling_rate * duration), endpoint=False)
    if signal_type == 'Sine Wave':
        clean = amplitude * np.sin(2 * np.pi * frequency * t)
    elif signal_type == 'Cosine Wave':
        clean = amplitude * np.cos(2 * np.pi * frequency * t)
    elif signal_type == 'Square Wave':
        clean = amplitude * signal.square(2 * np.pi * frequency * t)
    elif signal_type == 'AM Signal':
        carrier = np.cos(2 * np.pi * frequency * t)
        modulator = 0.5 * amplitude * np.sin(2 * np.pi * (frequency / 4) * t)
        clean = (1.0 + modulator) * carrier
    elif signal_type == 'FM Signal':
        modulation_index = 5.0
        clean = amplitude * np.sin(2 * np.pi * frequency * t + modulation_index * np.sin(2 * np.pi * (frequency / 4) * t))
    else:
        clean = np.zeros_like(t)

    noise = noise_level * np.random.normal(scale=amplitude * 0.2, size=t.shape)
    noisy = clean + noise
    return t, clean, noisy


def apply_low_pass_filter(signal_data, cutoff_freq, sampling_rate, order=4):
    """Apply a Butterworth low-pass filter to reduce noise."""
    nyquist = 0.5 * sampling_rate
    normalized_cutoff = min(cutoff_freq / nyquist, 0.99)
    b, a = signal.butter(order, normalized_cutoff, btype='low', analog=False)
    filtered = signal.filtfilt(b, a, signal_data)
    return filtered


def compute_fft(signal_data, sampling_rate):
    """Compute the FFT frequency spectrum of a signal."""
    n = len(signal_data)
    fft_values = np.fft.fft(signal_data)
    fft_freq = np.fft.fftfreq(n, d=1.0 / sampling_rate)
    fft_magnitude = np.abs(fft_values) / n
    positive = fft_freq >= 0
    return fft_freq[positive], fft_magnitude[positive]


def save_figure(figure, prefix='rt_signal'):
    """Save the Matplotlib figure to a PNG file with timestamp."""
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    filename = f'{prefix}_{timestamp}.png'
    filepath = os.path.join(os.getcwd(), filename)
    figure.savefig(filepath, dpi=180, bbox_inches='tight')
    return filepath


class RealTimeSignalApp:
    """Main application class for the signal processing GUI."""

    def __init__(self, root):
        self.root = root
        self.root.title('Real-Time Signal Processing and Visualization System')
        self.root.geometry('1180x760')
        self.root.configure(bg='#22222b')
        self.root.resizable(False, False)
        self.animating = False
        self.animation_index = 0
        self.duration = 1.0
        self.sampling_rate = 2000

        self._setup_styles()
        self._create_widgets()
        self._create_figure()

    def _setup_styles(self):
        style = ttk.Style(self.root)
        style.theme_use('clam')
        style.configure('TFrame', background='#2b2d42')
        style.configure('TLabel', background='#2b2d42', foreground='white', font=('Segoe UI', 10))
        style.configure('TButton', background='#4e5d6c', foreground='white', font=('Segoe UI', 10, 'bold'), padding=8)
        style.map('TButton', background=[('active', '#607b96')])
        style.configure('TCombobox', fieldbackground='#44475a', background='#44475a', foreground='white')
        style.configure('TEntry', fieldbackground='#44475a', foreground='white')

    def _create_widgets(self):
        top_frame = ttk.Frame(self.root, padding=(20, 15, 10, 10))
        top_frame.place(x=10, y=10, width=1160, height=130)

        title = ttk.Label(top_frame, text='Real-Time Signal Processing and Visualization System', font=('Segoe UI', 16, 'bold'))
        title.pack(anchor='center', pady=(0, 8))

        description = ('A professional ECE mini-project for realtime waveform generation, FFT analysis, modulation, '
                       'noise filtering, and visualization. Ideal for resumes and mini-project demonstrations.')
        desc_label = ttk.Label(top_frame, text=description, wraplength=1120, justify='center')
        desc_label.pack(anchor='center')

        controls_frame = ttk.Frame(self.root, padding=(20, 10, 20, 10))
        controls_frame.place(x=10, y=150, width=1160, height=120)

        ttk.Label(controls_frame, text='Signal Type:').grid(row=0, column=0, sticky='w', padx=8, pady=8)
        self.signal_type = ttk.Combobox(controls_frame, values=['Sine Wave', 'Cosine Wave', 'Square Wave', 'AM Signal', 'FM Signal'], state='readonly', width=18)
        self.signal_type.set('Sine Wave')
        self.signal_type.grid(row=0, column=1, padx=8, pady=8)

        ttk.Label(controls_frame, text='Amplitude:').grid(row=0, column=2, sticky='w', padx=8, pady=8)
        self.amp_entry = ttk.Entry(controls_frame, width=16)
        self.amp_entry.insert(0, '1.0')
        self.amp_entry.grid(row=0, column=3, padx=8, pady=8)

        ttk.Label(controls_frame, text='Frequency (Hz):').grid(row=0, column=4, sticky='w', padx=8, pady=8)
        self.freq_entry = ttk.Entry(controls_frame, width=16)
        self.freq_entry.insert(0, '5.0')
        self.freq_entry.grid(row=0, column=5, padx=8, pady=8)

        ttk.Label(controls_frame, text='Noise Level:').grid(row=1, column=0, sticky='w', padx=8, pady=8)
        self.noise_entry = ttk.Entry(controls_frame, width=16)
        self.noise_entry.insert(0, '0.15')
        self.noise_entry.grid(row=1, column=1, padx=8, pady=8)

        ttk.Label(controls_frame, text='Filter Cutoff (Hz):').grid(row=1, column=2, sticky='w', padx=8, pady=8)
        self.cutoff_entry = ttk.Entry(controls_frame, width=16)
        self.cutoff_entry.insert(0, '20.0')
        self.cutoff_entry.grid(row=1, column=3, padx=8, pady=8)

        controls_frame.grid_columnconfigure(6, weight=1)

        buttons_frame = ttk.Frame(self.root, padding=(20, 10, 20, 10))
        buttons_frame.place(x=10, y=280, width=1160, height=70)

        generate_button = ttk.Button(buttons_frame, text='Generate Signal', command=self.generate_signal)
        generate_button.pack(side='left', padx=10)

        start_button = ttk.Button(buttons_frame, text='Start Animation', command=self.start_animation)
        start_button.pack(side='left', padx=10)

        stop_button = ttk.Button(buttons_frame, text='Stop Animation', command=self.stop_animation)
        stop_button.pack(side='left', padx=10)

        save_button = ttk.Button(buttons_frame, text='Save Graph', command=self.save_graph)
        save_button.pack(side='left', padx=10)

        reset_button = ttk.Button(buttons_frame, text='Reset', command=self.reset_controls)
        reset_button.pack(side='left', padx=10)

        exit_button = ttk.Button(buttons_frame, text='Exit', command=self.root.quit)
        exit_button.pack(side='right', padx=10)

    def _create_figure(self):
        fig = plt.Figure(figsize=(11.5, 7.0), dpi=100, facecolor='#22222b')
        self.figure = fig
        self.canvas = FigureCanvasTkAgg(fig, master=self.root)
        self.canvas.get_tk_widget().place(x=10, y=360, width=1160, height=390)

        self.axes_original = fig.add_subplot(3, 1, 1)
        self.axes_noisy = fig.add_subplot(3, 1, 2)
        self.axes_fft = fig.add_subplot(3, 1, 3)

        self.animation_line, = self.axes_original.plot([], [], color='#66d9ef', linewidth=2, label='Oscilloscope')
        self.axes_original.set_facecolor('#2b2d42')

        self.generate_signal(initial=True)

    def generate_signal(self, initial=False):
        try:
            amplitude = float(self.amp_entry.get())
            frequency = float(self.freq_entry.get())
            noise_level = float(self.noise_entry.get())
            cutoff_freq = float(self.cutoff_entry.get())
            signal_type = self.signal_type.get()

            if amplitude <= 0 or frequency <= 0:
                raise ValueError('Amplitude and frequency must be positive.')
            if noise_level < 0:
                raise ValueError('Noise level cannot be negative.')
            if cutoff_freq <= 0:
                raise ValueError('Cutoff frequency must be positive.')

            self.time_data, self.clean_signal, self.noisy_signal = generate_waveform(
                signal_type, amplitude, frequency, noise_level,
                duration=self.duration, sampling_rate=self.sampling_rate)
            self.filtered_signal = apply_low_pass_filter(self.noisy_signal, cutoff_freq, self.sampling_rate)
            self.freq_axis, self.spectrum = compute_fft(self.noisy_signal, self.sampling_rate)

            self._draw_plots(signal_type, amplitude, frequency, noise_level, cutoff_freq)
            if not initial:
                filepath = save_figure(self.figure, prefix='rt_signal')
                messagebox.showinfo('Success', 'Signal Generated Successfully')
                print(f'Signal Generated Successfully. Saved graph to: {filepath}')
        except ValueError as err:
            messagebox.showerror('Input Error', f'Invalid input: {err}')

    def _draw_plots(self, signal_type, amplitude, frequency, noise_level, cutoff_freq):
        self.axes_original.clear()
        self.axes_noisy.clear()
        self.axes_fft.clear()

        self.axes_original.plot(self.time_data, self.clean_signal, color='#8be9fd', linewidth=1.8, label='Original Signal')
        self.axes_original.plot(self.time_data, self.noisy_signal, color='#ff79c6', linewidth=1.2, alpha=0.7, label='Noisy Signal')
        self.axes_original.plot(self.time_data, self.filtered_signal, color='#50fa7b', linewidth=1.8, alpha=0.9, label='Filtered Signal')
        self.axes_original.set_title('Time-Domain Signals', color='white')
        self.axes_original.set_xlabel('Time (seconds)', color='white')
        self.axes_original.set_ylabel('Amplitude', color='white')
        self.axes_original.grid(True, linestyle='--', alpha=0.5)
        self.axes_original.legend(loc='upper right', facecolor='#2b2d42', edgecolor='white', fontsize=8)
        self.axes_original.set_facecolor('#2b2d42')

        self.axes_noisy.plot(self.time_data, self.noisy_signal, color='#ffb86c', linewidth=1.8)
        self.axes_noisy.plot(self.time_data, self.filtered_signal, color='#50fa7b', linewidth=1.6)
        self.axes_noisy.set_title('Noisy vs Filtered Signal', color='white')
        self.axes_noisy.set_xlabel('Time (seconds)', color='white')
        self.axes_noisy.set_ylabel('Amplitude', color='white')
        self.axes_noisy.grid(True, linestyle='--', alpha=0.5)
        self.axes_noisy.legend(['Noisy Signal', 'Filtered Signal'], loc='upper right', facecolor='#2b2d42', edgecolor='white', fontsize=8)
        self.axes_noisy.set_facecolor('#2b2d42')

        self.axes_fft.plot(self.freq_axis, self.spectrum, color='#bd93f9', linewidth=1.8)
        self.axes_fft.set_title('Frequency Spectrum (FFT)', color='white')
        self.axes_fft.set_xlabel('Frequency (Hz)', color='white')
        self.axes_fft.set_ylabel('Magnitude', color='white')
        self.axes_fft.grid(True, linestyle='--', alpha=0.5)
        self.axes_fft.set_xlim(0, self.sampling_rate / 2)
        self.axes_fft.set_facecolor('#2b2d42')

        self.figure.tight_layout(pad=2.0)
        self.canvas.draw()

    def start_animation(self):
        if not self.animating:
            self.animating = True
            self.animation_index = 0
            self._animate()
            messagebox.showinfo('Animation', 'Oscilloscope animation started.')

    def stop_animation(self):
        self.animating = False
        messagebox.showinfo('Animation', 'Oscilloscope animation stopped.')

    def _animate(self):
        if not self.animating:
            return

        window_size = int(self.sampling_rate * 0.2)
        start = self.animation_index
        end = start + window_size
        if end > len(self.time_data):
            self.animation_index = 0
            start = 0
            end = window_size
        self.animation_index += int(self.sampling_rate * 0.01)

        segment_time = self.time_data[start:end]
        segment_signal = self.noisy_signal[start:end]

        self.axes_original.lines = []
        self.axes_original.clear()
        self.axes_original.plot(self.time_data, self.clean_signal, color='#44475a', linewidth=1.2, alpha=0.4)
        self.axes_original.plot(segment_time, segment_signal, color='#8be9fd', linewidth=2.4)
        self.axes_original.set_title('Real-Time Oscilloscope View', color='white')
        self.axes_original.set_xlabel('Time (seconds)', color='white')
        self.axes_original.set_ylabel('Amplitude', color='white')
        self.axes_original.grid(True, linestyle='--', alpha=0.5)
        self.axes_original.set_facecolor('#2b2d42')

        self.figure.tight_layout(pad=2.0)
        self.canvas.draw()

        self.root.after(50, self._animate)

    def save_graph(self):
        filepath = save_figure(self.figure, prefix='rt_signal_saved')
        messagebox.showinfo('Saved', f'Graph saved as: {filepath}')
        print(f'Graph saved to: {filepath}')

    def reset_controls(self):
        self.signal_type.set('Sine Wave')
        self.amp_entry.delete(0, tk.END)
        self.amp_entry.insert(0, '1.0')
        self.freq_entry.delete(0, tk.END)
        self.freq_entry.insert(0, '5.0')
        self.noise_entry.delete(0, tk.END)
        self.noise_entry.insert(0, '0.15')
        self.cutoff_entry.delete(0, tk.END)
        self.cutoff_entry.insert(0, '20.0')
        self.animating = False
        self.generate_signal(initial=True)
        messagebox.showinfo('Reset', 'Controls have been reset.')


def main():
    root = tk.Tk()
    app = RealTimeSignalApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()

# Signal processing comments:
# - Signal processing is the analysis and manipulation of signals to extract
#   useful information and improve system performance.
# - FFT converts a time-domain waveform into the frequency domain for spectral
#   analysis, which is essential in communications and DSP.
# - Modulation techniques like AM and FM are used in communication systems to
#   transmit information over carrier waves.
# - Low-pass filtering removes high-frequency noise while preserving the desired
#   signal content, enabling cleaner signal recovery.
# - Applications include wireless communication, audio systems, radar, and data
#   acquisition in sensor networks.
