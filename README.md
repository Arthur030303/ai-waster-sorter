# AI Waste Sorter

A lightweight AI-powered waste classification system using MobileNetV2.

## Features
- 📸 Image classification
- 🎥 Real-time webcam detection
- 📊 Confidence scores & accuracy metrics
- 💾 Low storage (~14MB model)
- 🐍 Python 3.10+ compatible

## Quick Start
```bash
# Clone and setup
git clone &lt;repository-url&gt;
cd ai-waste-sorter
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# Train model
python data/download_dataset.py
python data/organize_data.py
python models/train.py

# Run
python src/image_classifier.py path/to/image.jpg
python src/webcam_classifier.py