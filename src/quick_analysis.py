import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load fixed data
df = pd.read_csv("data/features/audio_features_fixed.csv")

# Separate classes
healthy = df[df['class'] == 'healthy']
anomaly = df[df['class'] == 'anomaly']

print(f"Healthy samples: {len(healthy)}")
print(f"Anomaly samples: {len(anomaly)}")

# Plot feature distributions
fig, axes = plt.subplots(2, 3, figsize=(15, 8))

# ACI
axes[0,0].hist(healthy['aci'], alpha=0.7, label='Healthy', bins=30, color='green')
axes[0,0].hist(anomaly['aci'], alpha=0.7, label='Anomaly', bins=30, color='red')
axes[0,0].set_xlabel('ACI')
axes[0,0].set_ylabel('Count')
axes[0,0].legend()
axes[0,0].set_title('ACI Distribution')

# BI
axes[0,1].hist(healthy['bi'], alpha=0.7, label='Healthy', bins=30, color='green')
axes[0,1].hist(anomaly['bi'], alpha=0.7, label='Anomaly', bins=30, color='red')
axes[0,1].set_xlabel('BI')
axes[0,1].set_ylabel('Count')
axes[0,1].legend()
axes[0,1].set_title('BI Distribution')

# NDSI
axes[0,2].hist(healthy['ndsi'], alpha=0.7, label='Healthy', bins=30, color='green')
axes[0,2].hist(anomaly['ndsi'], alpha=0.7, label='Anomaly', bins=30, color='red')
axes[0,2].set_xlabel('NDSI')
axes[0,2].set_ylabel('Count')
axes[0,2].legend()
axes[0,2].set_title('NDSI Distribution')

# Scatter: ACI vs NDSI
axes[1,0].scatter(healthy['aci'], healthy['ndsi'], alpha=0.5, label='Healthy', color='green', s=10)
axes[1,0].scatter(anomaly['aci'], anomaly['ndsi'], alpha=0.5, label='Anomaly', color='red', s=10)
axes[1,0].set_xlabel('ACI')
axes[1,0].set_ylabel('NDSI')
axes[1,0].legend()
axes[1,0].set_title('ACI vs NDSI')

# Boxplot comparison
features_box = ['aci', 'bi', 'ndsi']
for i, feat in enumerate(features_box):
    data = [healthy[feat].values, anomaly[feat].values]
    axes[1,1].boxplot(data, labels=['Healthy', 'Anomaly'], positions=[i*3, i*3+1])
axes[1,1].set_xticks([0.5, 3.5, 6.5])
axes[1,1].set_xticklabels(['ACI', 'BI', 'NDSI'])
axes[1,1].set_ylabel('Value')
axes[1,1].set_title('Feature Comparison')

# Print statistics
print("\n📊 STATISTICS:")
print("Feature | Healthy Mean | Anomaly Mean | Difference")
print("-" * 50)
for feat in ['aci', 'bi', 'ndsi']:
    h_mean = healthy[feat].mean()
    a_mean = anomaly[feat].mean()
    diff = abs(h_mean - a_mean)
    print(f"{feat:7} | {h_mean:12.4f} | {a_mean:12.4f} | {diff:10.4f}")

plt.tight_layout()
plt.savefig('results/fixed_feature_analysis.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\n📈 Plot saved to: results/fixed_feature_analysis.png")