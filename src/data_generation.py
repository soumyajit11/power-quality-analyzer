import numpy as np
import pandas as pd
import yaml
import os

def load_config():
    """Load configuration from YAML file"""
    with open("config/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    return config

def generate_normal_waveform(t, config):
    """Generate a normal AC waveform"""
    amplitude = config['signal']['normal_amplitude']
    frequency = config['signal']['normal_frequency']
    
    signal = amplitude * np.sin(2 * np.pi * frequency * t)
    return signal

def add_harmonics(signal, t, config):
    """Add harmonic distortions to the signal"""
    fundamental_freq = config['signal']['normal_frequency']
    harmonic_amplitudes = config['signal']['harmonic_amplitudes']
    harmonic_phases = config['signal']['harmonic_phases']
    
    distorted_signal = signal.copy()
    
    # Add odd harmonics (3rd, 5th, 7th, 9th)
    for i, (amp, phase) in enumerate(zip(harmonic_amplitudes, harmonic_phases)):
        harmonic_freq = fundamental_freq * (2 * (i + 1) + 1)  # 3rd, 5th, 7th, 9th
        harmonic_component = amp * np.sin(2 * np.pi * harmonic_freq * t + phase)
        distorted_signal += harmonic_component
    
    return distorted_signal

def add_voltage_sag(signal, t, config):
    """Add a voltage sag to the signal"""
    sag_depth = config['signal']['sag_depth']
    sag_duration = config['signal']['sag_duration']
    
    sag_signal = signal.copy()
    sag_start = 0.03  # Start sag at 30ms
    sag_end = sag_start + sag_duration
    
    # Apply sag to the middle portion of the signal
    sag_indices = np.where((t >= sag_start) & (t <= sag_end))
    sag_signal[sag_indices] *= (1 - sag_depth)
    
    return sag_signal

def add_voltage_swell(signal, t, config):
    """Add a voltage swell to the signal"""
    swell_depth = config['signal']['swell_depth']
    swell_duration = config['signal']['swell_duration']
    
    swell_signal = signal.copy()
    swell_start = 0.03  # Start swell at 30ms
    swell_end = swell_start + swell_duration
    
    # Apply swell to the middle portion of the signal
    swell_indices = np.where((t >= swell_start) & (t <= swell_end))
    swell_signal[swell_indices] *= (1 + swell_depth)
    
    return swell_signal

def add_noise(signal, config):
    """Add random noise to the signal"""
    noise_level = config['signal']['noise_level']
    noise = np.random.normal(0, noise_level, len(signal))
    return signal + noise

def generate_sample(config, event_type="normal"):
    """Generate a sample waveform with specified event type"""
    sample_rate = config['data']['sample_rate']
    duration = config['data']['duration']
    fundamental_freq = config['data']['fundamental_freq']
    
    # Create time array
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    
    # Generate base signal
    signal = generate_normal_waveform(t, config)
    
    # Apply specified event
    if event_type == "normal":
        pass  # No modifications needed
    elif event_type == "harmonic":
        signal = add_harmonics(signal, t, config)
    elif event_type == "sag":
        signal = add_voltage_sag(signal, t, config)
    elif event_type == "swell":
        signal = add_voltage_swell(signal, t, config)
    elif event_type == "harmonic_sag":
        signal = add_harmonics(signal, t, config)
        signal = add_voltage_sag(signal, t, config)
    elif event_type == "harmonic_swell":
        signal = add_harmonics(signal, t, config)
        signal = add_voltage_swell(signal, t, config)
    else:
        raise ValueError(f"Unknown event type: {event_type}")
    
    # Add noise to all signals
    signal = add_noise(signal, config)
    
    return t, signal

def generate_dataset(config, num_samples_per_class=200):
    """Generate a dataset of waveforms with different power quality events"""
    event_types = ["normal", "harmonic", "sag", "swell", "harmonic_sag", "harmonic_swell"]
    
    data = []
    labels = []
    
    for event_type in event_types:
        for i in range(num_samples_per_class):
            t, signal = generate_sample(config, event_type)
            data.append(signal)
            labels.append(event_type)
    
    # Convert to DataFrame
    df = pd.DataFrame(data)
    df['label'] = labels
    
    return df

def save_dataset(df, file_path):
    """Save dataset to CSV file"""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    df.to_csv(file_path, index=False)
    print(f"Dataset saved to {file_path}")

def load_dataset(file_path):
    """Load dataset from CSV file"""
    df = pd.read_csv(file_path)
    return df