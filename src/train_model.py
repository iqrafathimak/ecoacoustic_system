import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, classification_report,
                           roc_curve, auc, roc_auc_score)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
import joblib
import warnings
warnings.filterwarnings('ignore')

class AnomalyDetector:
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.results = {}
        
    def load_and_prepare_data(self, features_path):
        """Load features and prepare for training"""
        print("📁 Loading features data...")
        df = pd.read_csv(features_path)
        
        # Check if we have the fixed file
        if 'class' not in df.columns:
            print("❌ 'class' column not found. Using file path to infer labels...")
            df['class'] = df['file_path'].apply(lambda x: 'healthy' if 'healthy' in str(x).lower() else 'anomaly')
        
        print(f"✅ Loaded {len(df)} samples")
        print(f"📊 Class distribution:\n{df['class'].value_counts()}")
        
        # Select features for training
        feature_cols = ['aci', 'bi', 'ndsi', 'spectral_centroid', 
                       'spectral_bandwidth', 'zcr', 'rms']
        
        # Check which features exist
        available_features = [col for col in feature_cols if col in df.columns]
        print(f"🔧 Using features: {available_features}")
        
        X = df[available_features].values
        y = df['class'].values
        
        # Encode labels (healthy=0, anomaly=1)
        y_encoded = self.label_encoder.fit_transform(y)
        print(f"🏷️  Labels encoded: {dict(zip(self.label_encoder.classes_, range(len(self.label_encoder.classes_))))}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"\n📊 Data split:")
        print(f"  Training: {X_train.shape[0]} samples")
        print(f"  Testing: {X_test.shape[0]} samples")
        print(f"  Features: {X_train.shape[1]}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test, available_features
    
    def train_models(self, X_train, y_train):
        """Train multiple models and compare performance"""
        print("\n🎯 Training models...")
        
        # Define models to try
        models_to_train = {
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'SVM': SVC(probability=True, random_state=42),
            'Logistic Regression': LogisticRegression(random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42),
            'KNN': KNeighborsClassifier()
        }
        
        # Train each model
        for name, model in models_to_train.items():
            print(f"  Training {name}...")
            model.fit(X_train, y_train)
            self.models[name] = model
        
        print("✅ All models trained successfully!")
        return self.models
    
    def evaluate_models(self, X_test, y_test):
        """Evaluate all trained models"""
        print("\n📊 Evaluating models...")
        
        results = []
        
        for name, model in self.models.items():
            # Predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            # Store results
            result = {
                'Model': name,
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1
            }
            
            if y_pred_proba is not None:
                roc_auc = roc_auc_score(y_test, y_pred_proba)
                result['ROC-AUC'] = roc_auc
            
            results.append(result)
            
            print(f"  {name}:")
            print(f"    Accuracy: {accuracy:.4f}")
            print(f"    Precision: {precision:.4f}")
            print(f"    Recall: {recall:.4f}")
            print(f"    F1-Score: {f1:.4f}")
            if 'ROC-AUC' in result:
                print(f"    ROC-AUC: {result['ROC-AUC']:.4f}")
        
        # Convert to DataFrame
        results_df = pd.DataFrame(results)
        self.results = results_df
        
        # Find best model
        best_model_name = results_df.loc[results_df['F1-Score'].idxmax(), 'Model']
        best_model = self.models[best_model_name]
        
        print(f"\n🏆 Best model: {best_model_name} (F1-Score: {results_df['F1-Score'].max():.4f})")
        
        return results_df, best_model, best_model_name
    
    def detailed_evaluation(self, model, X_test, y_test, model_name):
        """Create detailed evaluation plots and reports"""
        print(f"\n🔍 Detailed evaluation for {model_name}...")
        
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        
        # Classification report
        print("\n📋 Classification Report:")
        print(classification_report(y_test, y_pred, 
                                   target_names=self.label_encoder.classes_))
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Create visualizations
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # 1. Confusion Matrix Heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.label_encoder.classes_, 
                   yticklabels=self.label_encoder.classes_, ax=axes[0, 0])
        axes[0, 0].set_title(f'Confusion Matrix - {model_name}')
        axes[0, 0].set_xlabel('Predicted')
        axes[0, 0].set_ylabel('Actual')
        
        # 2. ROC Curve (if probabilities available)
        if y_pred_proba is not None:
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            roc_auc = auc(fpr, tpr)
            
            axes[0, 1].plot(fpr, tpr, color='darkorange', lw=2, 
                           label=f'ROC curve (AUC = {roc_auc:.3f})')
            axes[0, 1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            axes[0, 1].set_xlim([0.0, 1.0])
            axes[0, 1].set_ylim([0.0, 1.05])
            axes[0, 1].set_xlabel('False Positive Rate')
            axes[0, 1].set_ylabel('True Positive Rate')
            axes[0, 1].set_title(f'ROC Curve - {model_name}')
            axes[0, 1].legend(loc="lower right")
            axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Feature Importance (for tree-based models)
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1]
            
            axes[1, 0].bar(range(len(importances)), importances[indices])
            axes[1, 0].set_xlabel('Feature Index')
            axes[1, 0].set_ylabel('Importance')
            axes[1, 0].set_title(f'Feature Importance - {model_name}')
            axes[1, 0].set_xticks(range(len(importances)))
        
        # 4. Metrics Comparison Bar Plot
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        scores = [
            accuracy_score(y_test, y_pred),
            precision_score(y_test, y_pred),
            recall_score(y_test, y_pred),
            f1_score(y_test, y_pred)
        ]
        
        colors = ['blue', 'green', 'orange', 'red']
        bars = axes[1, 1].bar(metrics, scores, color=colors)
        axes[1, 1].set_ylim([0, 1.1])
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].set_title(f'Performance Metrics - {model_name}')
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, score in zip(bars, scores):
            height = bar.get_height()
            axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + 0.02,
                           f'{score:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(f'results/model_evaluation_{model_name.replace(" ", "_")}.png', 
                   dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"📈 Evaluation plots saved to: results/model_evaluation_{model_name.replace(' ', '_')}.png")
        
        return cm
    
    def save_best_model(self, model, model_name, features):
        """Save the best model and metadata"""
        print(f"\n💾 Saving best model ({model_name})...")
        
        # Save model
        model_path = f'models/best_model_{model_name.replace(" ", "_")}.pkl'
        joblib.dump(model, model_path)
        
        # Save scaler
        scaler_path = 'models/scaler.pkl'
        joblib.dump(self.scaler, scaler_path)
        
        # Save label encoder
        encoder_path = 'models/label_encoder.pkl'
        joblib.dump(self.label_encoder, encoder_path)
        
        # Save feature list
        feature_info = {
            'features': features,
            'feature_count': len(features),
            'model_name': model_name,
            'classes': list(self.label_encoder.classes_)
        }
        
        import json
        with open('models/model_metadata.json', 'w') as f:
            json.dump(feature_info, f, indent=4)
        
        print(f"✅ Model saved to: {model_path}")
        print(f"✅ Scaler saved to: {scaler_path}")
        print(f"✅ Label encoder saved to: {encoder_path}")
        print(f"✅ Metadata saved to: models/model_metadata.json")
        
        return model_path
    
        def create_anomaly_detection_system(self, model, features, model_name):
            """Create a simple anomaly detection system"""
            print("\n🔧 Creating anomaly detection system...")
        
            model_path = f'models/best_model_{model_name.replace(" ", "_")}.pkl'
        
            system_code = f'''
    # ECO-ACOUSTIC ANOMALY DETECTION SYSTEM
    # Generated from trained model

    import joblib
    import numpy as np
    import librosa
    import warnings
    warnings.filterwarnings('ignore')

    class EcoAcousticAnomalyDetector:
        def __init__(self, model_path='{model_path}', scaler_path='models/scaler.pkl'):
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            self.features = {features}
        
        def extract_features(self, audio_path, sr=22050):
            """Extract features from audio file"""
            # Load audio
            audio, _ = librosa.load(audio_path, sr=sr)
        
            # Calculate features (simplified version - use your full feature extraction in production)
            aci = self._calculate_aci(audio)
            bi = self._calculate_bi(audio)
            ndsi = self._calculate_ndsi(audio)
        
            # Spectral features
            spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr))
            spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=audio, sr=sr))
        
            # Time-domain features
            zcr = np.mean(librosa.feature.zero_crossing_rate(audio))
            rms = np.mean(librosa.feature.rms(y=audio))
        
            # Return feature vector
            return np.array([[aci, bi, ndsi, spectral_centroid, spectral_bandwidth, zcr, rms]])
    
        def predict(self, audio_path):
            """Predict if audio contains anomaly"""
            features = self.extract_features(audio_path)
            features_scaled = self.scaler.transform(features)
        
            prediction = self.model.predict(features_scaled)
            probability = self.model.predict_proba(features_scaled)
        
            return {{
                'prediction': 'healthy' if prediction[0] == 1 else 'anomaly',
                'confidence': float(np.max(probability)),
                'anomaly_probability': float(probability[0][0]),  # Probability of anomaly (class 0)
                'healthy_probability': float(probability[0][1])   # Probability of healthy (class 1)
            }}
        
        def _calculate_aci(self, audio, n_fft=2048, hop_length=512):
            """Acoustic Complexity Index (simplified)"""
            S = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop_length))
            diff = np.abs(np.diff(S, axis=1))
            sum_diff = np.sum(diff)
            sum_S = np.sum(S[:, 1:])
            return sum_diff / sum_S if sum_S > 0 else 0
    
        def _calculate_bi(self, audio, n_fft=2048, hop_length=512, sr=22050):
            """Bioacoustic Index (simplified)"""
            S = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop_length))
            freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
            bio_mask = (freqs >= 2000) & (freqs <= 8000)
            if np.sum(bio_mask) == 0:
                return 0
            bio_spectrum = S[bio_mask, :]
            return np.mean(bio_spectrum)
    
        def _calculate_ndsi(self, audio, n_fft=2048, hop_length=512, sr=22050):
            """Normalized Difference Soundscape Index (simplified)"""
            S = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop_length))
            freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        
            bio_mask = (freqs >= 2000) & (freqs <= 8000)
            anthro_mask = (freqs >= 0) & (freqs <= 2000)
        
            if np.sum(bio_mask) == 0 or np.sum(anthro_mask) == 0:
                return 0
        
            bio_power = np.mean(S[bio_mask, :])
            anthro_power = np.mean(S[anthro_mask, :])
        
            return (bio_power - anthro_power) / (bio_power + anthro_power) if (bio_power + anthro_power) > 0 else 0

    # USAGE EXAMPLE:
    if __name__ == "__main__":
        # Initialize detector
        detector = EcoAcousticAnomalyDetector()
    
        # Test with an audio file
        test_file = "test_audio.wav"  # Replace with your audio file
        try:
            result = detector.predict(test_file)
            print("🔍 ECO-ACOUSTIC ANOMALY DETECTION RESULT")
            print("=" * 40)
            print(f"File: {test_file}")
            print(f"Prediction: {result['prediction'].upper()}")
            print(f"Confidence: {result['confidence']:.2%}")
            print(f"Anomaly Probability: {result['anomaly_probability']:.2%}")
            print(f"Healthy Probability: {result['healthy_probability']:.2%}")
            print("=" * 40)
        
            if result['prediction'] == 'anomaly':
                print("⚠️  ANOMALY DETECTED! Further investigation recommended.")
            else:
                print("✅ HEALTHY ECOSYSTEM SOUND DETECTED.")
            
        except Exception as e:
            print(f"Error: {e}")
            print("Please ensure the audio file exists and is in WAV format.")
    '''
        
            with open('anomaly_detector.py', 'w') as f:
                f.write(system_code)
        
            print("✅ Anomaly detection system code saved to: anomaly_detector.py")
            print("📝 Usage example included in the file.")
def main():
    print("=" * 60)
    print("          ECO-ACOUSTIC ANOMALY DETECTION - MODEL TRAINING")
    print("=" * 60)
    
    # Initialize detector
    detector = AnomalyDetector()
    
    # Load and prepare data
    features_path = "data/features/audio_features_fixed.csv"
    X_train, X_test, y_train, y_test, features = detector.load_and_prepare_data(features_path)
    
    # Train models
    detector.train_models(X_train, y_train)
    
    # Evaluate models
    results_df, best_model, best_model_name = detector.evaluate_models(X_test, y_test)
    
    # Save results
    results_df.to_csv('results/model_comparison.csv', index=False)
    print(f"\n💾 Model comparison saved to: results/model_comparison.csv")
    
    # Detailed evaluation of best model
    cm = detector.detailed_evaluation(best_model, X_test, y_test, best_model_name)
    
    # Save best model
    detector.save_best_model(best_model, best_model_name, features)
    
    # Create anomaly detection system
    detector.create_anomaly_detection_system(best_model, features, best_model_name)
    
    print("\n" + "=" * 60)
    print("✅ MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    
    # Print final summary
    print("\n📋 FINAL SUMMARY:")
    print(f"   Best Model: {best_model_name}")
    print(f"   Test Accuracy: {results_df[results_df['Model'] == best_model_name]['Accuracy'].values[0]:.4f}")
    print(f"   Test F1-Score: {results_df[results_df['Model'] == best_model_name]['F1-Score'].values[0]:.4f}")
    print(f"   Features Used: {len(features)}")
    print(f"   Total Samples: {len(X_train) + len(X_test)}")
    
    return detector

if __name__ == "__main__":
    # Create necessary directories
    import os
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # Run training
    detector = main()