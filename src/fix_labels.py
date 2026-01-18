import pandas as pd
import os
import numpy as np

def fix_class_labels():
    # Load the features CSV
    features_path = "data/features/audio_features.csv"
    
    if not os.path.exists(features_path):
        print(f"❌ Features file not found: {features_path}")
        return
    
    df = pd.read_csv(features_path)
    print(f"✅ Loaded {len(df)} samples")
    
    # Fix class labels based on file path
    print("\n🔍 Fixing class labels...")
    
    healthy_count = 0
    anomaly_count = 0
    unknown_count = 0
    
    for idx, row in df.iterrows():
        file_path = str(row['file_path']).lower()
        
        if 'healthy' in file_path:
            df.at[idx, 'class'] = 'healthy'
            healthy_count += 1
        elif 'anomaly' in file_path:
            df.at[idx, 'class'] = 'anomaly'
            anomaly_count += 1
        else:
            df.at[idx, 'class'] = 'unknown'
            unknown_count += 1
    
    print(f"✅ Labels fixed:")
    print(f"   Healthy: {healthy_count}")
    print(f"   Anomaly: {anomaly_count}")
    print(f"   Unknown: {unknown_count}")
    
    # Save fixed version
    fixed_path = "data/features/audio_features_fixed.csv"
    df.to_csv(fixed_path, index=False)
    
    # Show summary
    print(f"\n📊 Class distribution:")
    print(df['class'].value_counts())
    
    # Calculate differences
    healthy = df[df['class'] == 'healthy']
    anomaly = df[df['class'] == 'anomaly']
    
    if len(healthy) > 0 and len(anomaly) > 0:
        print("\n🔍 Feature differences:")
        print(f"   ACI: Healthy={healthy['aci'].mean():.4f}, Anomaly={anomaly['aci'].mean():.4f}, Diff={abs(healthy['aci'].mean() - anomaly['aci'].mean()):.4f}")
        print(f"   BI: Healthy={healthy['bi'].mean():.4f}, Anomaly={anomaly['bi'].mean():.4f}, Diff={abs(healthy['bi'].mean() - anomaly['bi'].mean()):.4f}")
        print(f"   NDSI: Healthy={healthy['ndsi'].mean():.4f}, Anomaly={anomaly['ndsi'].mean():.4f}, Diff={abs(healthy['ndsi'].mean() - anomaly['ndsi'].mean()):.4f}")
    
    print(f"\n💾 Saved fixed features to: {fixed_path}")
    
    return df

if __name__ == "__main__":
    fix_class_labels()