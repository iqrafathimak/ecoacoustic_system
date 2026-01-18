import os
import sys
from anomaly_detector import EcoAcousticAnomalyDetector

def test_external_audio():
    print("🎵 ECO-ACOUSTIC ANOMALY DETECTOR - EXTERNAL AUDIO TEST")
    print("=" * 60)
    
    # Initialize detector
    detector = EcoAcousticAnomalyDetector()
    
    # Get audio files from command line or folder
    if len(sys.argv) > 1:
        # Test files provided as command line arguments
        audio_files = sys.argv[1:]
    else:
        # Look for audio files in current directory
        audio_files = [f for f in os.listdir('.') 
                      if f.lower().endswith(('.wav', '.mp3', '.flac', '.ogg', '.m4a'))]
    
    if not audio_files:
        print("❌ No audio files found!")
        print("\n📌 Usage:")
        print("  python test_external.py audio1.wav audio2.mp3 ...")
        print("\n📌 Or place audio files in current folder and run:")
        print("  python test_external.py")
        return
    
    print(f"🔍 Found {len(audio_files)} audio file(s) to test")
    
    results = []
    
    for audio_file in audio_files:
        try:
            print(f"\n{'='*40}")
            print(f"📁 Processing: {audio_file}")
            
            # Check file size
            file_size = os.path.getsize(audio_file) / (1024*1024)  # MB
            if file_size > 10:
                print(f"⚠️  Warning: Large file ({file_size:.2f} MB), may take time...")
            
            # Make prediction
            result = detector.predict(audio_file)
            
            # Display results
            print(f"\n📊 RESULTS:")
            print(f"  Prediction: {result['prediction'].upper()}")
            print(f"  Confidence: {result['confidence']:.2%}")
            print(f"  Anomaly Probability: {result['anomaly_probability']:.2%}")
            print(f"  Healthy Probability: {result['healthy_probability']:.2%}")
            
            # Visual indicator
            if result['prediction'] == 'anomaly':
                print(f"  🚨 STATUS: ANOMALY DETECTED!")
                if result['anomaly_probability'] > 0.7:
                    print(f"  ⚠️  HIGH CONFIDENCE ANOMALY - Action recommended!")
            else:
                print(f"  ✅ STATUS: HEALTHY ECOSYSTEM")
                if result['healthy_probability'] > 0.7:
                    print(f"  🌿 HIGH CONFIDENCE - Ecosystem appears healthy")
            
            results.append({
                'file': audio_file,
                'prediction': result['prediction'],
                'confidence': result['confidence'],
                'anomaly_prob': result['anomaly_probability']
            })
            
        except Exception as e:
            print(f"❌ Error processing {audio_file}: {e}")
            print(f"   Make sure it's an audio file (WAV, MP3, etc.)")
    
    # Summary
    print(f"\n{'='*60}")
    print("📋 SUMMARY OF RESULTS:")
    
    if results:
        anomaly_count = sum(1 for r in results if r['prediction'] == 'anomaly')
        healthy_count = len(results) - anomaly_count
        
        print(f"  Total files tested: {len(results)}")
        print(f"  Healthy predictions: {healthy_count}")
        print(f"  Anomaly predictions: {anomaly_count}")
        
        if anomaly_count > 0:
            print(f"\n⚠️  ALERT: {anomaly_count} anomaly(s) detected!")
            print("   Files with anomalies:")
            for r in results:
                if r['prediction'] == 'anomaly':
                    print(f"   - {r['file']} ({r['anomaly_prob']:.2%} probability)")
    
    print("\n✅ Testing complete!")

if __name__ == "__main__":
    test_external_audio()