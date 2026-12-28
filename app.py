import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib.cm as cm
import timm
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="Deepfake Face Detector", layout="wide")


@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = hf_hub_download(
        repo_id="TechPuneet2220/deepfake-face-detection",
        filename="best.pt",
    )
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=2).to(device)
    state_dict = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(state_dict)
    model.eval()
    return model, device


model, device = load_model()

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def predict_with_gradcam(image):
    activations, gradients = [], []

    def forward_hook(module, inp, out):
        activations.append(out.detach())

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    target_layer = model.conv_head
    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_full_backward_hook(backward_hook)

    try:
        orig = image.convert("RGB").resize((224, 224))
        input_tensor = tf(orig).unsqueeze(0).to(device)
        input_tensor.requires_grad_(True)

        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1)[0]

        pred_idx = torch.argmax(probs).item()
        model.zero_grad()
        logits[0, pred_idx].backward()

        acts = activations[0][0]
        grads = gradients[0][0]
        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=0)).cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        heatmap = np.uint8(255 * cam)
        heatmap_img = Image.fromarray(heatmap).resize((224, 224), Image.BILINEAR)
        heatmap_rgb = cm.jet(np.array(heatmap_img) / 255.0)[:, :, :3]

        orig_np = np.array(orig) / 255.0
        overlay = np.clip(0.55 * orig_np + 0.45 * heatmap_rgb, 0, 1)
        overlay_img = Image.fromarray(np.uint8(overlay * 255))

        return float(probs[0]), float(probs[1]), overlay_img
    finally:
        fh.remove()
        bh.remove()


st.title("Deepfake Face Detector")
st.write("Upload a face image to run EfficientNet-B0 inference and view a Grad-CAM map.")

uploaded_file = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    with st.spinner("Running inference..."):
        fake_prob, real_prob, overlay_img = predict_with_gradcam(image)

    col1, col2 = st.columns(2)
    col1.image(image, caption="Input", use_container_width=True)
    col2.image(overlay_img, caption="Grad-CAM", use_container_width=True)

    st.divider()

    if abs(fake_prob - real_prob) < 0.1:
        st.warning(f"Borderline result (Fake: {fake_prob * 100:.2f}%, Real: {real_prob * 100:.2f}%)")
    elif fake_prob > real_prob:
        st.error(f"Prediction: Fake ({fake_prob * 100:.2f}%)")
    else:
        st.success(f"Prediction: Real ({real_prob * 100:.2f}%)")

    c1, c2 = st.columns(2)
    c1.metric("Fake probability", f"{fake_prob * 100:.2f}%")
    c2.metric("Real probability", f"{real_prob * 100:.2f}%")
