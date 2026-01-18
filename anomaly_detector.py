# ECO-ACOUSTIC ANOMALY DETECTION SYSTEM
# Generated from trained model

import joblib
import numpy as np
import librosa
import warnings
warnings.filterwarnings('ignore')

class EcoAcousticAnomalyDetector:
    def __init__(self, model_path='models/best_model_Random_Forest.pkl', scaler_path='models/scaler.pkl'):
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.features = ['aci', 'bi', 'ndsi', 'spectral_centroid', 'spectral_bandwidth', 'zcr', 'rms']
        
    def extract_features(self, audio_path, sr=22050):
        """Extract features from audio file"""
        # Load audio
        audio, _ = librosa.load(audio_path, sr=sr)
        
        # Calculate features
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
        
        return {
            'prediction': 'healthy' if prediction[0] == 1 else 'anomaly',
            'confidence': float(np.max(probability)),
            'anomaly_probability': float(probability[0][0]),  # Probability of anomaly (class 0)
            'healthy_probability': float(probability[0][1])   # Probability of healthy (class 1)
        }
        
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

def demo_detector():
    """Demonstrate the anomaly detector with sample files"""
    print("🔍 ECO-ACOUSTIC ANOMALY DETECTION SYSTEM DEMO")
    print("=" * 50)
    
    # Initialize detector
    detector = EcoAcousticAnomalyDetector()
    
    # Test files (you need to create these or use existing ones)
    test_files = []
    
    # Check for test files in processed folder
    import os
    
    # Look for healthy test file
    if os.path.exists("data/processed/Healthy"):
        healthy_files = [f for f in os.listdir("data/processed/Healthy") if f.endswith('.wav')]
        if healthy_files:
            test_files.append(("data/processed/Healthy/" + healthy_files[0], "Expected: HEALTHY"))
    
    # Look for anomaly test file
    if os.path.exists("data/processed/Anomaly"):
        anomaly_files = [f for f in os.listdir("data/processed/Anomaly") if f.endswith('.wav')]
        if anomaly_files:
            test_files.append(("data/processed/Anomaly/" + anomaly_files[0], "Expected: ANOMALY"))
    
    if not test_files:
        print("❌ No test files found. Creating sample test files...")
        # Create dummy test files
        test_files = [
            ("test_healthy.wav", "Expected: HEALTHY"),
            ("test_anomaly.wav", "Expected: ANOMALY")
        ]
        print("⚠️  Please add actual audio files for testing")
    
    # Test each file
    for test_file, expected in test_files:
        if os.path.exists(test_file):
            try:
                result = detector.predict(test_file)
                
                print(f"\n📁 File: {test_file}")
                print(f"   {expected}")
                print(f"   ➤ Prediction: {result['prediction'].upper()}")
                print(f"   ➤ Confidence: {result['confidence']:.2%}")
                print(f"   ➤ Anomaly Probability: {result['anomaly_probability']:.2%}")
                print(f"   ➤ Healthy Probability: {result['healthy_probability']:.2%}")
                
                if result['prediction'] == 'anomaly':
                    print("   ⚠️  STATUS: ANOMALY DETECTED! Further investigation recommended.")
                else:
                    print("   ✅ STATUS: HEALTHY ECOSYSTEM SOUND DETECTED.")
                    
                # Check if prediction matches expectation
                if ("HEALTHY" in expected and result['prediction'] == 'healthy') or \
                   ("ANOMALY" in expected and result['prediction'] == 'anomaly'):
                    print("   🎯 CORRECT PREDICTION!")
                else:
                    print("   ❌ UNEXPECTED RESULT")
                    
            except Exception as e:
                print(f"❌ Error processing {test_file}: {e}")
        else:
            print(f"❌ File not found: {test_file}")
    
    print("\n" + "=" * 50)
    print("✅ DEMO COMPLETE!")
    print("\n📝 Usage Example:")
    print('''
# To use the detector in your own code:
detector = EcoAcousticAnomalyDetector()
result = detector.predict("your_audio_file.wav")
print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")
    ''')

# USAGE EXAMPLE:
if __name__ == "__main__":
    demo_detector()