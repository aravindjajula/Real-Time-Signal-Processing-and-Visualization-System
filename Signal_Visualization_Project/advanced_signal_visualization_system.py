"""
Advanced Signal Visualization System

A professional ECE mini-project in Python that allows users to generate,
visualize, and save signals using a modern Tkinter GUI. The project supports
sine, cosine, and square waves, and displays both the time-domain waveform and
its frequency spectrum using FFT.

This application is intended for portfolio-level demonstrations, showing
signal processing fundamentals, FFT analysis, and communication/DSP relevance.
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import tkinter as tk
from tkinter import ttk, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ---------------------------
# Signal processing functions
# ---------------------------

def generate_signal(signal_type, amplitude, frequency, duration=1.0, sampling_rate=1000):
    """Generate time-domain signal data for the selected waveform."""
    t = np.linspace(0, duration, int(sampling_rate * duration), endpoint=False)

    if signal_type == 'Sine Wave':
        y = amplitude * np.sin(2 * np.pi * frequency * t)
    elif signal_type == 'Cosine Wave':
        y = amplitude * np.cos(2 * np.pi * frequency * t)
    elif signal_type == 'Square Wave':
        y = amplitude * signal.square(2 * np.pi * frequency * t)
    else:
        raise ValueError('Unsupported signal type: ' + signal_type)

    return t, y


def compute_fft(signal_data, sampling_rate):
    """Compute the FFT magnitude and frequency axis for the input signal."""
    n = len(signal_data)
    fft_values = np.fft.fft(signal_data)
    fft_magnitude = np.abs(fft_values) / n
    freq = np.fft.fftfreq(n, d=1.0 / sampling_rate)

    # Keep only the positive half of the spectrum for visualization
    positive_indices = freq >= 0
    return freq[positive_indices], fft_magnitude[positive_indices]


# ---------------------------
# GUI and plotting functions
# ---------------------------

def save_graph_figure(fig, filename=None):
    """Save the current Matplotlib figure to a PNG file."""
    if filename is None:
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        filename = f'advanced_signal_visualization_{timestamp}.png'

    save_path = os.path.join(os.getcwd(), filename)
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    return save_path


def update_plot(canvas, figure, signal_type, amplitude, frequency):
    """Update the embedded plot with the new signal and its FFT."""
    sampling_rate = 1000
    duration = 1.0

    time_data, signal_data = generate_signal(signal_type, amplitude, frequency, duration, sampling_rate)
    freq_axis, spectrum = compute_fft(signal_data, sampling_rate)

    figure.clf()
    axes_time = figure.add_subplot(2, 1, 1)
    axes_freq = figure.add_subplot(2, 1, 2)

    color_map = {
        'Sine Wave': 'tab:blue',
        'Cosine Wave': 'tab:orange',
        'Square Wave': 'tab:green'
    }
    plot_color = color_map.get(signal_type, 'tab:blue')

    axes_time.plot(time_data, signal_data, color=plot_color, linewidth=2)
    axes_time.set_title(f'{signal_type} - Time Domain', fontsize=12)
    axes_time.set_xlabel('Time (seconds)', fontsize=10)
    axes_time.set_ylabel('Amplitude', fontsize=10)
    axes_time.grid(True, linestyle='--', alpha=0.6)

    axes_freq.plot(freq_axis, spectrum, color='tab:red', linewidth=2)
    axes_freq.set_title('Frequency Spectrum (FFT)', fontsize=12)
    axes_freq.set_xlabel('Frequency (Hz)', fontsize=10)
    axes_freq.set_ylabel('Magnitude', fontsize=10)
    axes_freq.grid(True, linestyle='--', alpha=0.6)
    axes_freq.set_xlim(0, sampling_rate / 2)

    figure.tight_layout(pad=2.0)
    canvas.draw()

    saved_file = save_graph_figure(figure)
    return saved_file


def on_generate_button(signal_menu, amp_entry, freq_entry, canvas, figure):
    """Handler for the Generate Signal button."""
    try:
        signal_type = signal_menu.get()
        amplitude = float(amp_entry.get())
        frequency = float(freq_entry.get())

        if amplitude <= 0 or frequency <= 0:
            raise ValueError('Amplitude and frequency must be positive values.')

        saved_filepath = update_plot(canvas, figure, signal_type, amplitude, frequency)
        messagebox.showinfo('Success', 'Signal Generated Successfully')
        print(f'Signal Generated Successfully; saved graph to: {saved_filepath}')
    except ValueError as err:
        messagebox.showerror('Input Error', f'Invalid input: {err}')


def on_save_button(figure):
    """Handler for the Save Graph button."""
    saved_filepath = save_graph_figure(figure)
    messagebox.showinfo('Save Complete', f'Graph saved as: {saved_filepath}')
    print(f'Graph saved successfully: {saved_filepath}')


def on_exit_button(root):
    """Handler for the Exit button."""
    root.destroy()


def create_gui():
    """Build the Tkinter GUI, embed the Matplotlib figure, and start the app."""
    root = tk.Tk()
    root.title('Advanced Signal Visualization System')
    root.geometry('960x720')
    root.resizable(False, False)

    style = ttk.Style(root)
    style.theme_use('clam')
    style.configure('TFrame', background='#f5f5f5')
    style.configure('TLabel', background='#f5f5f5', font=('Segoe UI', 10))
    style.configure('TButton', font=('Segoe UI', 10, 'bold'), padding=8)
    style.configure('TCombobox', padding=5)

    root.configure(background='#f5f5f5')

    top_frame = ttk.Frame(root, padding=(20, 15, 20, 10))
    top_frame.pack(fill='x')

    title_label = ttk.Label(top_frame, text='Advanced Signal Visualization System', font=('Segoe UI', 16, 'bold'))
    title_label.pack(anchor='center', pady=(0, 10))

    description = (
        'A beginner-friendly ECE mini project that generates waveforms and displays '
        'their time-domain waveform and frequency spectrum.'
    )
    desc_label = ttk.Label(top_frame, text=description, wraplength=900, justify='center')
    desc_label.pack(anchor='center')

    control_frame = ttk.Frame(root, padding=(20, 15, 20, 15), relief='ridge')
    control_frame.pack(fill='x', padx=20, pady=(10, 0))

    ttk.Label(control_frame, text='Select Signal Type:').grid(row=0, column=0, sticky='w', pady=6)
    signal_menu = ttk.Combobox(control_frame, values=['Sine Wave', 'Cosine Wave', 'Square Wave'], state='readonly', width=18)
    signal_menu.set('Sine Wave')
    signal_menu.grid(row=0, column=1, padx=10, pady=6)

    ttk.Label(control_frame, text='Amplitude:').grid(row=0, column=2, sticky='w', pady=6)
    amp_entry = ttk.Entry(control_frame, width=14)
    amp_entry.insert(0, '1.0')
    amp_entry.grid(row=0, column=3, padx=10, pady=6)

    ttk.Label(control_frame, text='Frequency (Hz):').grid(row=0, column=4, sticky='w', pady=6)
    freq_entry = ttk.Entry(control_frame, width=14)
    freq_entry.insert(0, '5.0')
    freq_entry.grid(row=0, column=5, padx=10, pady=6)

    button_frame = ttk.Frame(root, padding=(20, 10, 20, 10))
    button_frame.pack(fill='x', padx=20)

    figure = plt.Figure(figsize=(9.0, 5.0), dpi=100)
    canvas = FigureCanvasTkAgg(figure, master=root)
    canvas_widget = canvas.get_tk_widget()
    canvas_widget.pack(fill='both', expand=True, padx=20, pady=10)

    generate_button = ttk.Button(button_frame, text='Generate Signal', width=18,
                                 command=lambda: on_generate_button(signal_menu, amp_entry, freq_entry, canvas, figure))
    generate_button.pack(side='left', padx=8)

    save_button = ttk.Button(button_frame, text='Save Graph', width=18,
                             command=lambda: on_save_button(figure))
    save_button.pack(side='left', padx=8)

    exit_button = ttk.Button(button_frame, text='Exit', width=18, command=lambda: on_exit_button(root))
    exit_button.pack(side='right', padx=8)

    # Generate the initial plot on startup
    update_plot(canvas, figure, signal_menu.get(), float(amp_entry.get()), float(freq_entry.get()))

    root.mainloop()


# ---------------------------
# Main execution entry point
# ---------------------------

def main():
    create_gui()


if __name__ == '__main__':
    main()

# ---------------------------
# Comments on signal processing and applications
# ---------------------------
# Signal processing refers to analysis, transformation, and interpretation of
# signals such as voltage, current, audio, and radio waves.
# FFT (Fast Fourier Transform) is a critical tool that converts a time-domain
# signal into its frequency-domain representation for spectral analysis.
# Communication systems use FFT for modulation, filtering, and channel analysis.
# DSP (Digital Signal Processing) applies these techniques in applications such
# as wireless communication, audio processing, radar, and biomedical systems.
