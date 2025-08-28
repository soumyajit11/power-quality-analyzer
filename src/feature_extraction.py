import numpy as np
import pandas as pd
from tqdm import tqdm
from .signal_processing import extract_time_domain_features, extract_frequency_domain_features

def extract_features_from_dataset(df, sample_rate, fundamental_freq=60):
    """Extract features from all samples in the dataset"""
    features_list = []
    
    # Remove label column if present
    signal_columns = [col for col in df.columns if col != 'label']
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting features"):
        signal_data = row[signal_columns].values
        
        # Extract time-domain features
        time_features = extract_time_domain_features(signal_data)
        
        # Extract frequency-domain features
        freq_features = extract_frequency_domain_features(signal_data, sample_rate, fundamental_freq)
        
        # Combine all features
        all_features = {**time_features, **freq_features}
        
        # Add label if present
        if 'label' in row:
            all_features['label'] = row['label']
        
        features_list.append(all_features)
    
    # Convert to DataFrame
    features_df = pd.DataFrame(features_list)
    
    return features_df