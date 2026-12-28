# Deepfake Face Detection (EfficientNet-B0 + Grad-CAM)

A Computer Vision & Deep Learning web application that detects whether a face image is **Real** or **Fake (AI-Generated / Manipulated)**, complete with **Grad-CAM visual explanations** showing which facial regions influenced the prediction.

👉 **[Live Demo](https://deepfake-detection-app-oz92hq3zjurbrq9wqtzugb.streamlit.app/)** |
🤗 **[Model Weights (Hugging Face)](https://huggingface.co/TechPuneet2220/deepfake-face-detection)**

### Key Features:
- **Deep Learning Model:** Fine-tuned **EfficientNet-B0** (PyTorch + `timm`) trained on the `xhlulu/140k-real-and-fake-faces` dataset.
- **Cloud Model Hosting:** Model weights (`best.pt`) are hosted on **Hugging Face Hub** and downloaded automatically via `hf_hub_download` during inference.
- **Explainable AI (Grad-CAM):** Generates an attention heatmap overlaid on the input face to highlight manipulated or suspicious textures/regions.
- **Confidence Scores:** Displays clear probability scores for both **Real** and **Fake** classes.
- **Interactive UI:** Built with **Streamlit** for fast image upload, real-time inference, and side-by-side visualization.

### Tech Stack:
- **Language:** Python
- **Deep Learning:** PyTorch, Torchvision, `timm` (EfficientNet-B0)
- **Model Hosting:** Hugging Face Hub (`huggingface_hub`)
- **Explainability:** Grad-CAM
- **Web App & Visualization:** Streamlit, Matplotlib, Pillow, NumPy

### Run Locally:
- Clone: `git clone https://github.com/Puneet-2220/Deepfake-Detection-App.git`
- Open folder: `cd Deepfake-Detection-App`
- Install libraries: `pip install -r requirements.txt`
- Run app: `streamlit run app.py`

### Author:
**Puneet Sharma**  
Final-Year AI & Data Science Student, Rajasthan Technical University  
- **GitHub:** [Puneet-2220](https://github.com/Puneet-2220)
- **Linkedin** [Mr-Puneet](https://www.linkedin.com/in/mr-puneet-51a6bb220/)
- **Hugging Face:** [TechPuneet2220](https://huggingface.co/TechPuneet2220)
- **Live App:** [Deepfake Face Detector](https://deepfake-detection-app-oz92hq3zjurbrq9wqtzugb.streamlit.app/)
