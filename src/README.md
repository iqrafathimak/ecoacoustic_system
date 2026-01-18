# 🌿 Eco-acoustic Anomaly Detection Using AI

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.XXXXX/XXXXX-blue)]()

An AI-powered system for detecting anomalies in ecosystem soundscapes using acoustic indices and machine learning. This project was developed as part of the RV College of Engineering Experiential Learning program.

## 🎯 Features

- **Audio Preprocessing**: Silence removal, normalization, standardization
- **Acoustic Feature Extraction**: ACI, BI, NDSI, spectral features
- **Machine Learning Models**: Random Forest, SVM, Logistic Regression, Gradient Boosting, KNN
- **High Accuracy**: 86.6% accuracy with Random Forest
- **Ready-to-Use**: Complete anomaly detection system
- **Visualization**: Spectrograms, feature comparisons, model evaluations

## 📊 Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Random Forest | 86.57% | 85.23% | 88.81% | 86.99% | 91.07% |
| SVM | 81.98% | 81.08% | 83.92% | 82.47% | 88.17% |
| Gradient Boosting | 82.69% | 81.76% | 84.62% | 83.16% | 89.44% |

## 🚀 Quick Start

### Installation
```bash
# Clone repository
git clone https://github.com/yourusername/eco-acoustic-anomaly-detection.git
cd eco-acoustic-anomaly-detection

# Install dependencies
pip install -r requirements.txt