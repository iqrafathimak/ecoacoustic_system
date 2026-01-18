# Update src/check_preprocessing.py
import os
import librosa
import numpy as np
import matplotlib.pyplot as plt

def check_preprocessing():
    processed_dir = "data/processed"
    
    if not os.path.exists(processed_dir):
        print(f"❌ Processed directory doesn't exist at: {processed_dir}")
        print(f"Current directory: {os.getcwd()}")
        
        # Try to find it
        possible_paths = [
            "data/processed",
            "../data/processed",
            "./data/processed",
            "eco_acoustic_project/data/processed"
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                print(f"✅ Found at: {path}")
                processed_dir = path
                break
        
        if not os.path.exists(processed_dir):
            return
    
    print(f"✅ Processing directory: {processed_dir}")
    
    # Find all WAV files (case insensitive)
    healthy_files = []
    anomaly_files = []
    other_files = []
    
    for root, dirs, files in os.walk(processed_dir):
        for file in files:
            if file.lower().endswith('.wav'):
                full_path = os.path.join(root, file)
                # Check if path contains 'healthy' or 'anomaly' (case insensitive)
                path_lower = full_path.lower()
                if 'healthy' in path_lower:
                    healthy_files.append(full_path)
                elif 'anomaly' in path_lower:
                    anomaly_files.append(full_path)
                else:
                    other_files.append(full_path)
    
    print(f"\n📊 File Counts:")
    print(f"  Healthy files: {len(healthy_files)}")
    print(f"  Anomaly files: {len(anomaly_files)}")
    print(f"  Other files: {len(other_files)}")
    
    # List first few files
    if healthy_files:
        print(f"\n📁 First 3 Healthy files:")
        for f in healthy_files[:3]:
            print(f"  - {os.path.basename(f)}")
    
    if anomaly_files:
        print(f"\n📁 First 3 Anomaly files:")
        for f in anomaly_files[:3]:
            print(f"  - {os.path.basename(f)}")
    
    # Check a sample from each class if available
    if healthy_files and anomaly_files:
        print("\n🔍 Analyzing sample files...")
        
        try:
            # Load one file from each class
            healthy_audio, sr_h = librosa.load(healthy_files[0], sr=22050)
            anomaly_audio, sr_a = librosa.load(anomaly_files[0], sr=22050)
            
            print(f"📏 Sample details:")
            print(f"  Healthy: {len(healthy_audio)/sr_h:.2f} seconds, {sr_h} Hz")
            print(f"  Anomaly: {len(anomaly_audio)/sr_a:.2f} seconds, {sr_a} Hz")
            
            # Create visualization
            visualize_samples(healthy_audio, sr_h, anomaly_audio, sr_a)
            
        except Exception as e:
            print(f"❌ Error analyzing files: {e}")
    
    elif healthy_files or anomaly_files:
        print("\n⚠️  Only one class found. Checking what we have...")
        if healthy_files:
            audio, sr = librosa.load(healthy_files[0], sr=22050)
            print(f"Healthy sample: {len(audio)/sr:.2f} seconds")
        if anomaly_files:
            audio, sr = librosa.load(anomaly_files[0], sr=22050)
            print(f"Anomaly sample: {len(audio)/sr:.2f} seconds")
    else:
        print("\n❌ No WAV files found in processed directory!")
        
        # List what IS there
        print("\n📁 Contents of processed directory:")
        for item in os.listdir(processed_dir):
            item_path = os.path.join(processed_dir, item)
            if os.path.isdir(item_path):
                print(f"  📂 {item}/")
            else:
                print(f"  📄 {item}")

def visualize_samples(healthy_audio, sr_h, anomaly_audio, sr_a):
    """Create comparison visualization"""
    os.makedirs('results', exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Waveforms
    time_h = np.arange(len(healthy_audio)) / sr_h
    time_a = np.arange(len(anomaly_audio)) / sr_a
    
    axes[0, 0].plot(time_h, healthy_audio, color='green', alpha=0.7, linewidth=0.5)
    axes[0, 0].set_title('Healthy Audio (Waveform)', fontweight='bold')
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('Amplitude')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_xlim(0, min(5, time_h[-1]))  # Show first 5 seconds
    
    axes[0, 1].plot(time_a, anomaly_audio, color='red', alpha=0.7, linewidth=0.5)
    axes[0, 1].set_title('Anomaly Audio (Waveform)', fontweight='bold')
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel('Amplitude')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_xlim(0, min(5, time_a[-1]))  # Show first 5 seconds
    
    # Spectrograms
    D_h = librosa.amplitude_to_db(np.abs(librosa.stft(healthy_audio[:sr_h*5])), ref=np.max)
    D_a = librosa.amplitude_to_db(np.abs(librosa.stft(anomaly_audio[:sr_a*5])), ref=np.max)
    
    img_h = axes[1, 0].imshow(D_h, aspect='auto', origin='lower', 
                             extent=[0, 5, 0, sr_h/2], cmap='viridis')
    axes[1, 0].set_title('Healthy Audio (Spectrogram)', fontweight='bold')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('Frequency (Hz)')
    plt.colorbar(img_h, ax=axes[1, 0], label='dB')
    
    img_a = axes[1, 1].imshow(D_a, aspect='auto', origin='lower',
                             extent=[0, 5, 0, sr_a/2], cmap='viridis')
    axes[1, 1].set_title('Anomaly Audio (Spectrogram)', fontweight='bold')
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].set_ylabel('Frequency (Hz)')
    plt.colorbar(img_a, ax=axes[1, 1], label='dB')
    
    plt.suptitle('Preprocessed Audio Comparison: Healthy vs Anomaly', 
                fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    # Save and show
    output_path = 'results/preprocessing_check.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n📊 Visualization saved to: {output_path}")
    plt.show()

if __name__ == "__main__":
    check_preprocessing()