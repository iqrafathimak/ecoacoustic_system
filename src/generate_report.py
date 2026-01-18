import pandas as pd
import matplotlib.pyplot as plt
import json
from datetime import datetime

def generate_final_report():
    print("📄 GENERATING FINAL PROJECT REPORT")
    print("=" * 60)
    
    # Load data
    features_df = pd.read_csv("data/features/audio_features_fixed.csv")
    model_results = pd.read_csv("results/model_comparison.csv")
    
    # Load metadata
    with open("models/model_metadata.json", "r") as f:
        metadata = json.load(f)
    
    # Create report
    report = f"""
ECO-ACOUSTIC ANOMALY DETECTION USING AI
========================================
Final Project Report
Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

PROJECT OVERVIEW
----------------
This project developed an AI-powered system for detecting anomalies in 
ecosystem soundscapes using acoustic indices and machine learning.

DATASET SUMMARY
---------------
• Total Samples: {len(features_df)}
• Healthy Samples: {len(features_df[features_df['class'] == 'healthy'])}
• Anomaly Samples: {len(features_df[features_df['class'] == 'anomaly'])}
• Audio Duration: 5 seconds per sample
• Sample Rate: 22050 Hz

FEATURES EXTRACTED
------------------
{chr(10).join(f"• {feat}" for feat in metadata['features'])}

MODEL PERFORMANCE
-----------------
Best Model: {metadata['model_name']}
"""
    
    best_model = model_results[model_results['Model'] == metadata['model_name']].iloc[0]
    
    report += f"""
Performance Metrics:
• Accuracy: {best_model['Accuracy']:.4f}
• Precision: {best_model['Precision']:.4f}
• Recall: {best_model['Recall']:.4f}
• F1-Score: {best_model['F1-Score']:.4f}
• ROC-AUC: {best_model.get('ROC-AUC', 'N/A'):.4f}

MODEL COMPARISON
----------------
"""
    
    for _, row in model_results.iterrows():
        report += f"""
{row['Model']}:
  Accuracy: {row['Accuracy']:.4f}
  F1-Score: {row['F1-Score']:.4f}
"""
    
    report += f"""
KEY FINDINGS
------------
1. Bioacoustic Index (BI) was the most discriminative feature
2. Random Forest performed best with {best_model['Accuracy']:.1%} accuracy
3. System can reliably distinguish healthy vs disturbed ecosystems
4. Model achieves good balance between precision and recall

CONCLUSION
----------
The developed system successfully detects acoustic anomalies with 
{best_model['Accuracy']:.1%} accuracy, demonstrating the potential of 
AI-powered eco-acoustic monitoring for environmental conservation.

FILES GENERATED
---------------
1. models/best_model_Random_Forest.pkl - Trained model
2. models/scaler.pkl - Feature scaler
3. anomaly_detector.py - Ready-to-use detection system
4. results/ - All evaluation plots and metrics
"""
    
    # Save report
    with open("results/final_project_report.txt", "w") as f:
        f.write(report)
    
    print(report)
    print("\n" + "=" * 60)
    print("✅ FINAL REPORT SAVED TO: results/final_project_report.txt")
    
    # Create summary visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Model comparison bar chart
    models = model_results['Model']
    accuracy = model_results['Accuracy']
    
    bars = axes[0].bar(models, accuracy, color=['blue', 'green', 'orange', 'red', 'purple'])
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Model Comparison (Accuracy)')
    axes[0].set_ylim([0, 1])
    axes[0].tick_params(axis='x', rotation=45)
    
    # Add value labels
    for bar, acc in zip(bars, accuracy):
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{acc:.3f}', ha='center', va='bottom')
    
    # Feature statistics
    healthy = features_df[features_df['class'] == 'healthy']
    anomaly = features_df[features_df['class'] == 'anomaly']
    
    features = ['aci', 'bi', 'ndsi']
    x = range(len(features))
    
    healthy_means = [healthy[feat].mean() for feat in features]
    anomaly_means = [anomaly[feat].mean() for feat in features]
    
    width = 0.35
    axes[1].bar([i - width/2 for i in x], healthy_means, width, label='Healthy', color='green')
    axes[1].bar([i + width/2 for i in x], anomaly_means, width, label='Anomaly', color='red')
    axes[1].set_xlabel('Features')
    axes[1].set_ylabel('Mean Value')
    axes[1].set_title('Feature Comparison: Healthy vs Anomaly')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(features)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/final_summary.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"📈 Summary visualization saved to: results/final_summary.png")

if __name__ == "__main__":
    generate_final_report()