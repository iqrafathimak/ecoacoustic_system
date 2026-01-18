import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

def test_saved_model():
    print("🧪 TESTING SAVED MODEL")
    print("=" * 50)
    
    # Load test data
    df = pd.read_csv("data/features/audio_features_fixed.csv")
    
    # Load model and preprocessing objects
    model = joblib.load("models/best_model_Random_Forest.pkl")
    scaler = joblib.load("models/scaler.pkl")
    encoder = joblib.load("models/label_encoder.pkl")
    
    # Prepare test data
    feature_cols = ['aci', 'bi', 'ndsi', 'spectral_centroid', 
                   'spectral_bandwidth', 'zcr', 'rms']
    X = df[feature_cols].values
    y = encoder.transform(df['class'].values)  # anomaly=0, healthy=1
    
    # Scale features
    X_scaled = scaler.transform(X)
    
    # Make predictions
    y_pred = model.predict(X_scaled)
    y_pred_proba = model.predict_proba(X_scaled)
    
    # Calculate metrics
    accuracy = np.mean(y_pred == y)
    
    print(f"📊 MODEL PERFORMANCE ON FULL DATASET")
    print(f"   Accuracy: {accuracy:.4f}")
    print(f"   Samples: {len(df)}")
    print(f"   Features: {len(feature_cols)}")
    
    # Classification report
    print("\n📋 CLASSIFICATION REPORT:")
    print(classification_report(y, y_pred, target_names=encoder.classes_))
    
    # Confusion matrix
    cm = confusion_matrix(y, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=encoder.classes_,
                yticklabels=encoder.classes_)
    plt.title('Confusion Matrix - Full Dataset')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig('results/final_confusion_matrix.png', dpi=150)
    plt.show()
    
    # Feature importance
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(10, 6))
        plt.bar(range(len(importances)), importances[indices])
        plt.xticks(range(len(importances)), [feature_cols[i] for i in indices], rotation=45)
        plt.xlabel('Features')
        plt.ylabel('Importance')
        plt.title('Feature Importance (Random Forest)')
        plt.tight_layout()
        plt.savefig('results/feature_importance_final.png', dpi=150)
        plt.show()
        
        print("\n🔍 FEATURE IMPORTANCE:")
        for i, idx in enumerate(indices):
            print(f"   {i+1}. {feature_cols[idx]}: {importances[idx]:.4f}")
    
    # Test individual predictions
    print("\n🧪 SAMPLE PREDICTIONS:")
    sample_indices = np.random.choice(len(df), 5, replace=False)
    
    for i, idx in enumerate(sample_indices):
        features = X_scaled[idx:idx+1]
        actual = encoder.inverse_transform([y[idx]])[0]
        predicted = encoder.inverse_transform([y_pred[idx]])[0]
        proba = y_pred_proba[idx]
        
        print(f"\n  Sample {i+1}:")
        print(f"    File: {df.iloc[idx]['filename']}")
        print(f"    Actual: {actual}")
        print(f"    Predicted: {predicted}")
        print(f"    Confidence: {max(proba):.2%}")
        print(f"    Probabilities - Anomaly: {proba[0]:.2%}, Healthy: {proba[1]:.2%}")
    
    print("\n" + "=" * 50)
    print("✅ TESTING COMPLETE!")
    print(f"📈 Visualizations saved to 'results/' folder")

if __name__ == "__main__":
    test_saved_model()