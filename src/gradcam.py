"""Visualize where the model looks using Grad-CAM."""
import argparse

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision import models, transforms

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main(args):
    ckpt = torch.load("best_model.pt", map_location=DEVICE)
    model = models.resnet50()
    model.fc = nn.Linear(model.fc.in_features, len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(DEVICE)

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    img = Image.open(args.image).convert("RGB")
    x = tf(img).unsqueeze(0).to(DEVICE)

    cam = GradCAM(model=model, target_layers=[model.layer4[-1]])
    heat = cam(input_tensor=x)[0]
    rgb = np.array(img.resize((224, 224))) / 255.0
    out = show_cam_on_image(rgb.astype(np.float32), heat, use_rgb=True)
    Image.fromarray(out).save("gradcam_output.jpg")
    pred = ckpt["classes"][model(x).argmax().item()]
    print(f"Predicted: {pred} — saved gradcam_output.jpg")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    main(p.parse_args())
