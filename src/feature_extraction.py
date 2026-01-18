import os
import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm
import warnings
import argparse
import soundfile as sf
from scipy import stats, signal
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

class FeatureExtractor:
    def __init__(self, sr=22050, n_fft=2048, hop_length=512):
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.freq_bands = {
            'bio': (2000, 8000),    # Biophony range (bird/insect sounds)
            'anthro': (0, 2000),     # Anthropogenic noise
            'geophony': (0, 1000)    # Wind/water
        }
    
    def calculate_aci(self, audio):
        """Acoustic Complexity Index"""
        # Compute spectrogram
        S = np.abs(librosa.stft(audio, n_fft=self.n_fft, hop_length=self.hop_length))
        
        # Calculate difference between consecutive columns
        diff = np.abs(np.diff(S, axis=1))
        
        # Sum of differences divided by sum of spectrogram (avoid division by zero)
        sum_diff = np.sum(diff)
        sum_S = np.sum(S[:, 1:])  # Exclude first column since diff reduces columns
        
        if sum_S > 0:
            aci = sum_diff / sum_S
        else:
            aci = 0
        
        return aci
    
    def calculate_bi(self, audio):
        """Bioacoustic Index"""
        # Compute spectrogram
        S = np.abs(librosa.stft(audio, n_fft=self.n_fft, hop_length=self.hop_length))
        
        # Get frequencies
        freqs = librosa.fft_frequencies(sr=self.sr, n_fft=self.n_fft)
        
        # Focus on biophony range (2-8 kHz)
        bio_mask = (freqs >= self.freq_bands['bio'][0]) & (freqs <= self.freq_bands['bio'][1])
        
        if np.sum(bio_mask) == 0:
            return 0
        
        # Calculate mean amplitude in biophony range
        bio_spectrum = S[bio_mask, :]
        mean_amplitude = np.mean(bio_spectrum)
        
        # BI as area under the curve (simplified)
        bi = np.sum(mean_amplitude)
        
        return bi
    
    def calculate_ndsi(self, audio):
        """Normalized Difference Soundscape Index"""
        # Compute spectrogram
        S = np.abs(librosa.stft(audio, n_fft=self.n_fft, hop_length=self.hop_length))
        freqs = librosa.fft_frequencies(sr=self.sr, n_fft=self.n_fft)
        
        # Biophony band (2-8 kHz)
        bio_mask = (freqs >= self.freq_bands['bio'][0]) & (freqs <= self.freq_bands['bio'][1])
        
        # Anthropophony band (0-2 kHz)
        anthro_mask = (freqs >= self.freq_bands['anthro'][0]) & (freqs <= self.freq_bands['anthro'][1])
        
        if np.sum(bio_mask) == 0 or np.sum(anthro_mask) == 0:
            return 0
        
        # Calculate mean power in each band
        bio_power = np.mean(S[bio_mask, :])
        anthro_power = np.mean(S[anthro_mask, :])
        
        # NDSI formula
        if (bio_power + anthro_power) > 0:
            ndsi = (bio_power - anthro_power) / (bio_power + anthro_power)
        else:
            ndsi = 0
        
        return ndsi
    
    def calculate_spectral_features(self, audio):
        """Calculate additional spectral features"""
        # Spectral centroid
        spectral_centroid = np.mean(librosa.feature.spectral_centroid(
            y=audio, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length
        ))
        
        # Spectral bandwidth
        spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(
            y=audio, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length
        ))
        
        # Spectral rolloff
        spectral_rolloff = np.mean(librosa.feature.spectral_rolloff(
            y=audio, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length
        ))
        
        # Zero crossing rate
        zcr = np.mean(librosa.feature.zero_crossing_rate(audio, frame_length=self.n_fft, hop_length=self.hop_length))
        
        # RMS energy
        rms = np.mean(librosa.feature.rms(y=audio, frame_length=self.n_fft, hop_length=self.hop_length))
        
        return {
            'spectral_centroid': spectral_centroid,
            'spectral_bandwidth': spectral_bandwidth,
            'spectral_rolloff': spectral_rolloff,
            'zcr': zcr,
            'rms': rms
        }
    
    def generate_mel_spectrogram(self, audio):
        """Generate mel-spectrogram for CNN features"""
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=self.sr, n_fft=self.n_fft, 
            hop_length=self.hop_length, n_mels=128
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db
    
    def extract_all_features(self, audio_path, save_spectrogram=False):
        """Extract all features from an audio file"""
        try:
            # Load audio
            audio, sr = librosa.load(audio_path, sr=self.sr)
            
            # Calculate acoustic indices
            aci = self.calculate_aci(audio)
            bi = self.calculate_bi(audio)
            ndsi = self.calculate_ndsi(audio)
            
            # Calculate spectral features
            spectral_features = self.calculate_spectral_features(audio)
            
            # Generate mel-spectrogram
            mel_spec = self.generate_mel_spectrogram(audio)
            
            # Save spectrogram if requested
            spec_path = None
            if save_spectrogram:
                # Create spectrogram path
                rel_path = os.path.relpath(audio_path, '../data/processed')
                spec_filename = os.path.splitext(rel_path)[0] + '_spec.npy'
                spec_path = os.path.join('../data/features/spectrograms', spec_filename)
                os.makedirs(os.path.dirname(spec_path), exist_ok=True)
                np.save(spec_path, mel_spec)
                spec_path = spec_path  # Store relative path
            
            # Compile all features
            features = {
                'file_path': audio_path,
                'filename': os.path.basename(audio_path),
                'duration': len(audio) / sr,
                'sample_rate': sr,
                'aci': aci,
                'bi': bi,
                'ndsi': ndsi,
                'spec_path': spec_path if save_spectrogram else None
            }
            features.update(spectral_features)
            
            return features
            
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
            return None

def extract_features_from_dataset(input_dir, output_csv='../data/features/audio_features.csv', 
                                  save_spectrograms=True):
    """Extract features from all audio files in directory"""
    
    # Create output directories
    os.makedirs('../data/features', exist_ok=True)
    if save_spectrograms:
        os.makedirs('../data/features/spectrograms', exist_ok=True)
    
    # Initialize extractor
    extractor = FeatureExtractor()
    
    # Find all audio files
    audio_files = []
    classes = []
    
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            if file.endswith('.wav'):
                full_path = os.path.join(root, file)
                audio_files.append(full_path)
                
                # Determine class from folder name
                if 'Healthy' in root:
                    classes.append('healthy')
                elif 'Anomaly' in root:
                    classes.append('anomaly')
                else:
                    classes.append('unknown')
    
    print(f"Found {len(audio_files)} audio files to process")
    print(f"Classes: {set(classes)}")
    
    # Extract features with progress bar
    all_features = []
    
    for i, (audio_path, cls) in enumerate(tqdm(zip(audio_files, classes), 
                                                total=len(audio_files), 
                                                desc="Extracting features")):
        features = extractor.extract_all_features(audio_path, save_spectrogram=save_spectrograms)
        
        if features is not None:
            features['class'] = cls
            all_features.append(features)
        
        # Progress update every 100 files
        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{len(audio_files)} files")
    
    # Convert to DataFrame
    if all_features:
        df = pd.DataFrame(all_features)
        
        # Save to CSV
        df.to_csv(output_csv, index=False)
        print(f"\n✅ Feature extraction complete!")
        print(f"📊 Extracted {len(df)} samples with {len(df.columns)} features")
        print(f"💾 Saved to: {output_csv}")
        
        if save_spectrograms:
            print(f"📈 Spectrograms saved to: ../data/features/spectrograms/")
        
        # Show summary statistics
        print("\n📋 Feature Summary:")
        print(f"  ACI range: [{df['aci'].min():.4f}, {df['aci'].max():.4f}]")
        print(f"  BI range: [{df['bi'].min():.4f}, {df['bi'].max():.4f}]")
        print(f"  NDSI range: [{df['ndsi'].min():.4f}, {df['ndsi'].max():.4f}]")
        print(f"  Classes: {df['class'].value_counts().to_dict()}")
        
        return df
    else:
        print("❌ No features extracted!")
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Extract acoustic features from audio files')
    parser.add_argument('--input', type=str, default='../data/processed',
                       help='Input directory with processed audio files')
    parser.add_argument('--output', type=str, default='../data/features/audio_features.csv',
                       help='Output CSV file for features')
    parser.add_argument('--no-spectrograms', action='store_true',
                       help='Skip saving spectrograms (faster)')
    
    args = parser.parse_args()
    
    print("🎵 Starting feature extraction...")
    print(f"📁 Input: {args.input}")
    print(f"💾 Output: {args.output}")
    print(f"📈 Save spectrograms: {not args.no_spectrograms}")
    
    df = extract_features_from_dataset(
        input_dir=args.input,
        output_csv=args.output,
        save_spectrograms=not args.no_spectrograms
    )
    
    if df is not None:
        print("\n✅ Feature extraction pipeline completed successfully!")