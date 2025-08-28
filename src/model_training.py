import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import yaml

def load_config():
    """Load configuration from YAML file"""
    with open("config/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    return config

def prepare_data(features_df):
    """Prepare data for model training"""
    # Separate features and labels
    X = features_df.drop('label', axis=1)
    y = features_df['label']
    
    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    return X, y_encoded, le

def train_models(X, y, config):
    """Train SVM and Neural Network models"""
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=config['model']['test_size'], 
        random_state=config['model']['random_state'],
        stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train SVM
    svm_params = config['model']['svm_params']
    svm_model = SVC(
        C=svm_params['C'],
        kernel=svm_params['kernel'],
        gamma=svm_params['gamma'],
        random_state=config['model']['random_state']
    )
    svm_model.fit(X_train_scaled, y_train)
    
    # Train Neural Network
    nn_params = config['model']['neural_network_params']
    nn_model = MLPClassifier(
        hidden_layer_sizes=nn_params['hidden_layer_sizes'],
        activation=nn_params['activation'],
        solver=nn_params['solver'],
        alpha=nn_params['alpha'],
        learning_rate=nn_params['learning_rate'],
        max_iter=nn_params['max_iter'],
        random_state=config['model']['random_state']
    )
    nn_model.fit(X_train_scaled, y_train)
    
    # Evaluate models
    svm_pred = svm_model.predict(X_test_scaled)
    nn_pred = nn_model.predict(X_test_scaled)
    
    svm_accuracy = accuracy_score(y_test, svm_pred)
    nn_accuracy = accuracy_score(y_test, nn_pred)
    
    print(f"SVM Accuracy: {svm_accuracy:.4f}")
    print(f"Neural Network Accuracy: {nn_accuracy:.4f}")
    
    # Detailed classification reports
    print("\nSVM Classification Report:")
    print(classification_report(y_test, svm_pred))
    
    print("\nNeural Network Classification Report:")
    print(classification_report(y_test, nn_pred))
    
    return svm_model, nn_model, scaler, X_test_scaled, y_test

def save_models(svm_model, nn_model, scaler, label_encoder, file_prefix):
    """Save trained models and preprocessing objects"""
    joblib.dump(svm_model, f"{file_prefix}_svm.pkl")
    joblib.dump(nn_model, f"{file_prefix}_nn.pkl")
    joblib.dump(scaler, f"{file_prefix}_scaler.pkl")
    joblib.dump(label_encoder, f"{file_prefix}_le.pkl")
    print("Models saved successfully")

def load_models(file_prefix):
    """Load trained models and preprocessing objects"""
    svm_model = joblib.load(f"{file_prefix}_svm.pkl")
    nn_model = joblib.load(f"{file_prefix}_nn.pkl")
    scaler = joblib.load(f"{file_prefix}_scaler.pkl")
    label_encoder = joblib.load(f"{file_prefix}_le.pkl")
    return svm_model, nn_model, scaler, label_encoder