import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

def analyze_features():
    # Load features
    features_path = "data/features/audio_features.csv"
    
    if not os.path.exists(features_path):
        print(f"❌ Features file not found: {features_path}")
        return
    
    df = pd.read_csv(features_path)
    print(f"✅ Loaded {len(df)} samples")
    print(f"📊 Features: {list(df.columns)}")
    
    # Class distribution
    print("\n📋 CLASS DISTRIBUTION:")
    class_counts = df['class'].value_counts()
    print(class_counts)
    
    # Basic statistics
    print("\n📊 FEATURE STATISTICS:")
    print(df[['aci', 'bi', 'ndsi', 'spectral_centroid', 'zcr']].describe())
    
    # Create visualizations
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 1. ACI comparison
    healthy_aci = df[df['class'] == 'healthy']['aci']
    anomaly_aci = df[df['class'] == 'anomaly']['aci']
    
    axes[0, 0].boxplot([healthy_aci, anomaly_aci], labels=['Healthy', 'Anomaly'])
    axes[0, 0].set_title('ACI Comparison')
    axes[0, 0].set_ylabel('ACI Value')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. BI comparison
    healthy_bi = df[df['class'] == 'healthy']['bi']
    anomaly_bi = df[df['class'] == 'anomaly']['bi']
    
    axes[0, 1].boxplot([healthy_bi, anomaly_bi], labels=['Healthy', 'Anomaly'])
    axes[0, 1].set_title('BI Comparison')
    axes[0, 1].set_ylabel('BI Value')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. NDSI comparison
    healthy_ndsi = df[df['class'] == 'healthy']['ndsi']
    anomaly_ndsi = df[df['class'] == 'anomaly']['ndsi']
    
    axes[0, 2].boxplot([healthy_ndsi, anomaly_ndsi], labels=['Healthy', 'Anomaly'])
    axes[0, 2].set_title('NDSI Comparison')
    axes[0, 2].set_ylabel('NDSI Value')
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. Scatter: ACI vs NDSI
    healthy = df[df['class'] == 'healthy']
    anomaly = df[df['class'] == 'anomaly']
    
    axes[1, 0].scatter(healthy['aci'], healthy['ndsi'], alpha=0.5, label='Healthy', color='green', s=20)
    axes[1, 0].scatter(anomaly['aci'], anomaly['ndsi'], alpha=0.5, label='Anomaly', color='red', s=20)
    axes[1, 0].set_xlabel('ACI')
    axes[1, 0].set_ylabel('NDSI')
    axes[1, 0].set_title('ACI vs NDSI Scatter')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 5. Spectral Centroid comparison
    axes[1, 1].hist(healthy['spectral_centroid'], bins=30, alpha=0.7, label='Healthy', color='green')
    axes[1, 1].hist(anomaly['spectral_centroid'], bins=30, alpha=0.7, label='Anomaly', color='red')
    axes[1, 1].set_xlabel('Spectral Centroid (Hz)')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Spectral Centroid Distribution')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # 6. Correlation heatmap for healthy class
    numeric_cols = ['aci', 'bi', 'ndsi', 'spectral_centroid', 'spectral_bandwidth', 'zcr', 'rms']
    corr_matrix = healthy[numeric_cols].corr()
    
    im = axes[1, 2].imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
    axes[1, 2].set_title('Feature Correlation (Healthy)')
    axes[1, 2].set_xticks(range(len(numeric_cols)))
    axes[1, 2].set_yticks(range(len(numeric_cols)))
    axes[1, 2].set_xticklabels(numeric_cols, rotation=45, ha='right')
    axes[1, 2].set_yticklabels(numeric_cols)
    plt.colorbar(im, ax=axes[1, 2])
    
    plt.tight_layout()
    plt.savefig('results/feature_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Print key insights
    print("\n🔍 KEY INSIGHTS:")
    print(f"1. ACI - Healthy mean: {healthy_aci.mean():.4f}, Anomaly mean: {anomaly_aci.mean():.4f}")
    print(f"2. BI - Healthy mean: {healthy_bi.mean():.4f}, Anomaly mean: {anomaly_bi.mean():.4f}")
    print(f"3. NDSI - Healthy mean: {healthy_ndsi.mean():.4f}, Anomaly mean: {anomaly_ndsi.mean():.4f}")
    
    # Check if features show clear separation
    aci_diff = abs(healthy_aci.mean() - anomaly_aci.mean())
    ndsi_diff = abs(healthy_ndsi.mean() - anomaly_ndsi.mean())
    
    print(f"\n📏 Separation Analysis:")
    print(f"   ACI difference: {aci_diff:.4f}")
    print(f"   NDSI difference: {ndsi_diff:.4f}")
    
    if aci_diff > 0.1 or ndsi_diff > 0.1:
        print("✅ Good separation between classes detected!")
    else:
        print("⚠️  Weak separation - may need more features or different approach")
    
    print(f"\n📊 Visualization saved to: results/feature_analysis.png")

if __name__ == "__main__":
    analyze_features()