import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import fft, fftfreq
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def plot_waveform(t, signal, title="Waveform"):
    """Plot time-domain waveform"""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=signal, mode='lines', name='Signal'))
    fig.update_layout(
        title=title,
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
        template="plotly_white"
    )
    return fig

def plot_fft(xf, magnitude, title="Frequency Spectrum"):
    """Plot frequency spectrum"""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xf, y=magnitude, mode='lines', name='Magnitude'))
    fig.update_layout(
        title=title,
        xaxis_title="Frequency (Hz)",
        yaxis_title="Magnitude",
        template="plotly_white"
    )
    return fig

def plot_comparison(t, original_signal, distorted_signal, title="Signal Comparison"):
    """Plot original vs distorted signal"""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=original_signal, mode='lines', name='Original'))
    fig.add_trace(go.Scatter(x=t, y=distorted_signal, mode='lines', name='Distorted'))
    fig.update_layout(
        title=title,
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
        template="plotly_white"
    )
    return fig

def plot_side_by_side(t, original_signal, distorted_signal, xf, magnitude, title="Power Quality Analysis"):
    """Plot time-domain and frequency-domain signals side by side"""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Original Signal", "Distorted Signal", "Frequency Spectrum", "Harmonic Components"),
        specs=[[{}, {}], [{"colspan": 2}, None]]
    )
    
    # Original signal
    fig.add_trace(go.Scatter(x=t, y=original_signal, mode='lines', name='Original'), row=1, col=1)
    
    # Distorted signal
    fig.add_trace(go.Scatter(x=t, y=distorted_signal, mode='lines', name='Distorted'), row=1, col=2)
    
    # Frequency spectrum
    fig.add_trace(go.Scatter(x=xf, y=magnitude, mode='lines', name='Spectrum'), row=2, col=1)
    
    # Highlight fundamental and harmonics
    fundamental_idx = np.argmin(np.abs(xf - 60))
    fig.add_trace(go.Scatter(x=[xf[fundamental_idx]], y=[magnitude[fundamental_idx]], 
                            mode='markers', marker=dict(size=10, color='red'), name='Fundamental'), row=2, col=1)
    
    # Add harmonics
    for i in range(3, 10, 2):  # 3rd, 5th, 7th, 9th harmonics
        harmonic_freq = 60 * i
        harmonic_idx = np.argmin(np.abs(xf - harmonic_freq))
        if harmonic_idx < len(magnitude):
            fig.add_trace(go.Scatter(x=[xf[harmonic_idx]], y=[magnitude[harmonic_idx]], 
                                    mode='markers', marker=dict(size=8, color='orange'), name=f'Harmonic {i}'), row=2, col=1)
    
    fig.update_layout(
        title=title,
        template="plotly_white",
        height=600
    )
    
    return fig

def plot_confusion_matrix(y_true, y_pred, class_names, title="Confusion Matrix"):
    """Plot confusion matrix"""
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=class_names,
        y=class_names,
        colorscale='Blues',
        text=cm,
        texttemplate="%{text}",
        hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>"
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        template="plotly_white"
    )
    
    return fig