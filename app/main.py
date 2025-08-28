import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from src.data_generation import generate_sample, load_config
from src.signal_processing import perform_fft, calculate_thd, detect_voltage_sag_swell
from src.model_training import load_models
import joblib
import yaml

# Page configuration
st.set_page_config(
    page_title="Power Quality Analyzer",
    page_icon="⚡",
    layout="wide"
)

# Load configuration
@st.cache_resource
def load_app_config():
    with open("../config/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    return config

# Load models
@st.cache_resource
def load_app_models():
    try:
        svm_model, nn_model, scaler, label_encoder = load_models("../models/trained_models/power_quality")
        return svm_model, nn_model, scaler, label_encoder
    except:
        return None, None, None, None

# Main app
def main():
    st.title("⚡ Power Quality Analyzer & Harmonic Distortion Detector")
    st.markdown("""
    This application analyzes voltage/current waveforms to detect power quality issues like harmonics, sags, and swells.
    """)
    
    # Load configuration and models
    config = load_app_config()
    svm_model, nn_model, scaler, label_encoder = load_app_models()
    models_loaded = all([svm_model, nn_model, scaler, label_encoder])
    
    # Sidebar
    st.sidebar.header("Settings")
    
    # Event type selection
    event_type = st.sidebar.selectbox(
        "Select Power Quality Event",
        ("normal", "harmonic", "sag", "swell", "harmonic_sag", "harmonic_swell")
    )
    
    # Model selection
    if models_loaded:
        model_option = st.sidebar.selectbox(
            "Select Model for Classification",
            ("SVM", "Neural Network")
        )
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["Signal Analysis", "Real-time Detection", "About"])
    
    with tab1:
        st.header("Signal Analysis")
        
        # Generate sample
        t, signal = generate_sample(config, event_type)
        
        # Perform FFT
        sample_rate = config['data']['sample_rate']
        xf, magnitude = perform_fft(signal, sample_rate)
        
        # Calculate metrics
        thd = calculate_thd(magnitude, config['data']['fundamental_freq'])
        sag_detected, swell_detected = detect_voltage_sag_swell(signal)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("THD", f"{thd*100:.2f}%")
        with col2:
            st.metric("Voltage Sag", "Detected" if sag_detected else "Not Detected")
        with col3:
            st.metric("Voltage Swell", "Detected" if swell_detected else "Not Detected")
        
        # Generate comparison with normal signal
        _, normal_signal = generate_sample(config, "normal")
        
        # Create plots
        from src.visualization import plot_side_by_side
        fig = plot_side_by_side(t, normal_signal, signal, xf, magnitude, f"Power Quality Analysis: {event_type}")
        st.plotly_chart(fig, use_container_width=True)
        
        # Show classification if models are loaded
        if models_loaded:
            st.subheader("Automatic Classification")
            
            # Extract features
            from src.feature_extraction import extract_features_from_dataset
            from src.signal_processing import extract_time_domain_features, extract_frequency_domain_features
            
            # Create a single-row DataFrame for the signal
            signal_df = pd.DataFrame([signal])
            
            # Extract features
            features = extract_features_from_dataset(signal_df, sample_rate, config['data']['fundamental_freq'])
            features = features.drop('label', axis=1, errors='ignore')
            
            # Scale features
            features_scaled = scaler.transform(features)
            
            # Make prediction
            if model_option == "SVM":
                prediction = svm_model.predict(features_scaled)
            else:
                prediction = nn_model.predict(features_scaled)
            
            # Decode prediction
            predicted_label = label_encoder.inverse_transform(prediction)[0]
            
            st.metric("Predicted Event Type", predicted_label)
    
    with tab2:
        st.header("Real-time Detection")
        st.info("This feature would connect to real hardware in a production environment.")
        
        # Simulate real-time detection
        if st.button("Simulate Real-time Detection"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Simulate processing multiple signals
            results = []
            for i in range(10):
                # Generate a random event
                event_types = ["normal", "harmonic", "sag", "swell"]
                random_event = np.random.choice(event_types, p=[0.6, 0.2, 0.1, 0.1])
                
                # Generate sample
                t, signal = generate_sample(config, random_event)
                
                # Perform FFT
                xf, magnitude = perform_fft(signal, sample_rate)
                
                # Calculate THD
                thd = calculate_thd(magnitude, config['data']['fundamental_freq'])
                
                # Detect sag/swell
                sag_detected, swell_detected = detect_voltage_sag_swell(signal)
                
                # Store results
                results.append({
                    "Event": random_event,
                    "THD (%)": thd * 100,
                    "Sag": "Yes" if sag_detected else "No",
                    "Swell": "Yes" if swell_detected else "No"
                })
                
                # Update progress
                progress_bar.progress((i + 1) / 10)
                status_text.text(f"Processing sample {i + 1}/10")
            
            # Display results
            results_df = pd.DataFrame(results)
            st.dataframe(results_df)
            
            # Summary
            st.subheader("Summary")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Normal Events", f"{sum(1 for r in results if r['Event'] == 'normal')}")
            with col2:
                st.metric("Harmonic Events", f"{sum(1 for r in results if r['Event'] == 'harmonic')}")
            with col3:
                st.metric("Disturbance Events", f"{sum(1 for r in results if r['Event'] in ['sag', 'swell'])}")
    
    with tab3:
        st.header("About")
        st.markdown("""
        This Power Quality Analyzer detects and classifies various power quality issues:
        
        - **Normal**: Clean sinusoidal waveform
        - **Harmonic Distortion**: Addition of harmonic frequencies (3rd, 5th, 7th, 9th)
        - **Voltage Sag**: Temporary reduction in voltage magnitude
        - **Voltage Swell**: Temporary increase in voltage magnitude
        - **Combined Events**: Harmonic distortion with sag or swell
        
        ### Methodology:
        1. **Signal Generation**: Synthetic waveforms are generated with various power quality issues
        2. **Signal Processing**: FFT is used to convert time-domain signals to frequency-domain
        3. **Feature Extraction**: Time-domain and frequency-domain features are extracted
        4. **Machine Learning**: SVM and Neural Network models classify the power quality events
        
        ### Metrics:
        - **THD (Total Harmonic Distortion)**: Measure of harmonic distortion
        - **RMS**: Root Mean Square value of the waveform
        - **Crest Factor**: Ratio of peak value to RMS value
        """)

if __name__ == "__main__":
    main()