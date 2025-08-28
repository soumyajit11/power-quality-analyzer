import numpy as np
from scipy.fft import fft, fftfreq
from scipy import signal
import matplotlib.pyplot as plt

def perform_fft(signal_data, sample_rate):
    """Perform Fast Fourier Transform on the signal"""
    n = len(signal_data)
    yf = fft(signal_data)
    xf = fftfreq(n, 1 / sample_rate)[:n//2]
    
    # Get magnitude spectrum (only positive frequencies)
    magnitude = 2.0/n * np.abs(yf[0:n//2])
    
    return xf, magnitude

def calculate_thd(magnitude, fundamental_freq=60, harmonic_range=5):
    """Calculate Total Harmonic Distortion (THD)"""
    # Find fundamental frequency component
    fundamental_idx = np.argmin(np.abs(xf - fundamental_freq))
    fundamental_mag = magnitude[fundamental_idx]
    
    # Find harmonics (2nd to specified range)
    harmonic_mags = []
    for i in range(2, harmonic_range + 1):
        harmonic_freq = fundamental_freq * i
        harmonic_idx = np.argmin(np.abs(xf - harmonic_freq))
        harmonic_mags.append(magnitude[harmonic_idx])
    
    # Calculate THD
    thd = np.sqrt(np.sum(np.square(harmonic_mags))) / fundamental_mag
    
    return thd

def calculate_rms(signal_data):
    """Calculate RMS value of the signal"""
    return np.sqrt(np.mean(np.square(signal_data)))

def detect_voltage_sag_swell(signal_data, threshold=0.1):
    """Detect voltage sags and swells"""
    rms_values = []
    window_size = int(len(signal_data) / 10)  # 10 windows
    
    # Calculate RMS in windows
    for i in range(0, len(signal_data), window_size):
        window = signal_data[i:i+window_size]
        rms_values.append(calculate_rms(window))
    
    rms_values = np.array(rms_values)
    avg_rms = np.mean(rms_values)
    
    # Detect sags and swells
    sag_detected = np.any(rms_values < (1 - threshold) * avg_rms)
    swell_detected = np.any(rms_values > (1 + threshold) * avg_rms)
    
    return sag_detected, swell_detected

def extract_time_domain_features(signal_data):
    """Extract time-domain features from the signal"""
    features = {}
    
    # Basic statistics
    features['mean'] = np.mean(signal_data)
    features['std'] = np.std(signal_data)
    features['max'] = np.max(signal_data)
    features['min'] = np.min(signal_data)
    features['rms'] = calculate_rms(signal_data)
    
    # Crest factor
    features['crest_factor'] = np.max(np.abs(signal_data)) / features['rms']
    
    # Form factor
    features['form_factor'] = features['rms'] / np.mean(np.abs(signal_data))
    
    # Skewness and kurtosis
    features['skewness'] = signal.skew(signal_data)
    features['kurtosis'] = signal.kurtosis(signal_data)
    
    return features

def extract_frequency_domain_features(signal_data, sample_rate, fundamental_freq=60):
    """Extract frequency-domain features from the signal"""
    features = {}
    
    # Perform FFT
    xf, magnitude = perform_fft(signal_data, sample_rate)
    
    # Fundamental frequency component
    fundamental_idx = np.argmin(np.abs(xf - fundamental_freq))
    features['fundamental_mag'] = magnitude[fundamental_idx]
    
    # Harmonic components
    for i in range(2, 10):  # 2nd to 9th harmonics
        harmonic_freq = fundamental_freq * i
        harmonic_idx = np.argmin(np.abs(xf - harmonic_freq))
        features[f'harmonic_{i}_mag'] = magnitude[harmonic_idx] if harmonic_idx < len(magnitude) else 0
    
    # Total Harmonic Distortion
    features['thd'] = calculate_thd(magnitude, fundamental_freq)
    
    # Frequency with maximum magnitude (excluding DC)
    features['max_freq'] = xf[np.argmax(magnitude[1:]) + 1]
    
    return features