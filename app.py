import gradio as gr
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib.cm as cm
import timm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load EfficientNet-B0 model
model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=2).to(device)
model.load_state_dict(torch.load("best.pt", map_location=device, weights_only=False))
model.eval()

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Grad-CAM hooks
target_layer = model.conv_head
activations, gradients = [], []

def forward_hook(module, input, output):
    activations.append(output.detach())

def backward_hook(module, grad_input, grad_output):
    gradients.append(grad_output[0].detach())

target_layer.register_forward_hook(forward_hook)
target_layer.register_full_backward_hook(backward_hook)

def predict_with_gradcam(image):
    if image is None:
        return None, None
    activations.clear()
    gradients.clear()
    
    orig = image.convert("RGB").resize((224, 224))
    input_tensor = tf(orig).unsqueeze(0).to(device)
    input_tensor.requires_grad_(True)
    
    output = model(input_tensor)
    probs = F.softmax(output, dim=1)[0]
    
    pred_idx = torch.argmax(probs).item()
    model.zero_grad()
    output[0, pred_idx].backward()
    
    acts = activations[0][0]
    grads = gradients[0][0]
    weights = grads.mean(dim=(1, 2), keepdim=True)
    cam = (weights * acts).sum(dim=0)
    cam = F.relu(cam).cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    
    heatmap = np.uint8(255 * cam)
    heatmap_img = Image.fromarray(heatmap).resize((224, 224), Image.BILINEAR)
    heatmap_colored = cm.jet(np.array(heatmap_img) / 255.0)[:, :, :3]
    
    orig_np = np.array(orig) / 255.0
    overlay = np.clip(0.55 * orig_np + 0.45 * heatmap_colored, 0, 1)
    overlay_img = Image.fromarray(np.uint8(overlay * 255))
    
    result_dict = {
        "Fake (AI-Generated / Manipulated)": float(probs[0]),
        "Real": float(probs[1])
    }
    return result_dict, overlay_img

demo = gr.Interface(
    fn=predict_with_gradcam,
    inputs=gr.Image(type="pil", label="Upload Face Image"),
    outputs=[
        gr.Label(num_top_classes=2, label="Prediction & Confidence"),
        gr.Image(type="pil", label="Grad-CAM Attention Heatmap")
    ],
    title="🕵️ Deepfake Face Detection (EfficientNet-B0 + Grad-CAM)",
    description="Upload any face image to detect whether it is Real or AI-Generated/Fake. The Grad-CAM heatmap highlights the regions the model focused on."
)

if __name__ == "__main__":
    demo.launch()
