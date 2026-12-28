# Deepfake Face Detection

Streamlit app for face image classification using a fine-tuned `efficientnet_b0` model (`timm` and PyTorch) with a Grad-CAM overlay. Model weights (`best.pt`) are downloaded from Hugging Face Hub on first load and cached for subsequent runs.

👉 **[Live Demo](https://deepfake-detection-app-oz92hq3zjurbrq9wqtzugb.streamlit.app/)** |
🤗 **[Model Weights (Hugging Face)](https://huggingface.co/TechPuneet2220/deepfake-face-detection)**

## Setup

```bash
git clone [https://github.com/Puneet-2220/Deepfake-Detection-App.git](https://github.com/Puneet-2220/Deepfake-Detection-App.git)
cd Deepfake-Detection-App
pip install -r requirements.txt
streamlit run app.py

### Author:
**Puneet Sharma**  
Final-Year AI & Data Science Student, Rajasthan Technical University  
- **GitHub:** [Puneet-2220](https://github.com/Puneet-2220)
- **Linkedin** [Mr-Puneet](https://www.linkedin.com/in/mr-puneet-51a6bb220/)
- **Hugging Face:** [TechPuneet2220](https://huggingface.co/TechPuneet2220)
- **Live App:** [Deepfake Face Detector](https://deepfake-detection-app-oz92hq3zjurbrq9wqtzugb.streamlit.app/)
