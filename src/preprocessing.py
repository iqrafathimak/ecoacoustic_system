import os
import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm
import warnings
import argparse
warnings.filterwarnings('ignore')

class AudioPreprocessor:
    def __init__(self, target_sr=22050):
        """Initialize preprocessor with target sample rate"""
        self.target_sr = target_sr
        
    def load_audio(self, file_path):
        """Load audio file with librosa"""
        try:
            audio, sr = librosa.load(file_path, sr=self.target_sr, mono=True)
            return audio, sr
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return None, None
    
    def remove_silence(self, audio, top_db=25):
        """Remove silent parts from audio"""
        if len(audio) == 0:
            return audio
            
        try:
            non_silent_intervals = librosa.effects.split(audio, top_db=top_db)
            if len(non_silent_intervals) > 0:
                audio_clean = np.concatenate([audio[start:end] for start, end in non_silent_intervals])
                return audio_clean
        except:
            pass
        return audio
    
    def normalize_audio(self, audio):
        """Normalize audio to [-1, 1] range"""
        if len(audio) > 0:
            max_val = np.max(np.abs(audio))
            if max_val > 0:
                return audio / max_val
        return audio
    
    def trim_fixed_length(self, audio, duration_seconds=5):
        """Trim or pad audio to fixed duration"""
        target_length = self.target_sr * duration_seconds
        
        if len(audio) > target_length:
            # Trim to target length
            return audio[:target_length]
        elif len(audio) < target_length:
            # Pad with zeros
            padding = target_length - len(audio)
            return np.pad(audio, (0, padding), mode='constant')
        else:
            return audio
    
    def process_file(self, input_path, output_path, duration_seconds=5):
        """Process a single audio file"""
        # Load audio
        audio, sr = self.load_audio(input_path)
        if audio is None:
            return False
        
        # Process steps
        audio = self.remove_silence(audio)
        audio = self.normalize_audio(audio)
        audio = self.trim_fixed_length(audio, duration_seconds)
        
        # Save processed file
        sf.write(output_path, audio, sr)
        return True

def preprocess_dataset(input_dir, output_dir, duration_seconds=5):
    """Process all audio files in a directory"""
    preprocessor = AudioPreprocessor()
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all audio files
    audio_extensions = ['.wav', '.mp3', '.flac', '.ogg', '.m4a']
    files_to_process = []
    
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            if any(file.lower().endswith(ext) for ext in audio_extensions):
                files_to_process.append(os.path.join(root, file))
    
    print(f"Found {len(files_to_process)} audio files to process")
    
    # Process files with progress bar
    successful = 0
    for file_path in tqdm(files_to_process, desc="Processing audio files"):
        # Create output path
        rel_path = os.path.relpath(file_path, input_dir)
        output_path = os.path.join(output_dir, rel_path)
        
        # Create subdirectories if needed
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Process and save
        if preprocessor.process_file(file_path, output_path, duration_seconds):
            successful += 1
    
    print(f"\nSuccessfully processed {successful}/{len(files_to_process)} files")
    return successful

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Preprocess audio files')
    parser.add_argument('--input', type=str, default='../data/raw/datasets',
                       help='Input directory with Healthy/Anomaly folders')
    parser.add_argument('--output', type=str, default='../data/processed',
                       help='Output directory for processed files')
    parser.add_argument('--duration', type=int, default=5,
                       help='Target duration in seconds (default: 5)')
    
    args = parser.parse_args()
    
    print("Starting audio preprocessing...")
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Target duration: {args.duration} seconds")
    
    success_count = preprocess_dataset(args.input, args.output, args.duration)
    
    if success_count > 0:
        print(f"\n✅ Preprocessing completed! Processed {success_count} files.")
        print(f"Processed files saved to: {args.output}")
    else:
        print("\n❌ Preprocessing failed or no files processed.")