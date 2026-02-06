import torch
import matplotlib.pyplot as plt
from unet import UNet
from diffusion import Diffusion

def plot_images(images):
    plt.figure(figsize=(10, 10))

    for i in range(min(9, images.shape[0])):
        plt.subplot(3, 3, i + 1)
        img = (images[i].permute(1, 2, 0).cpu().numpy() + 1) / 2
        plt.imshow(img, cmap="gray")
        plt.axis("off")
    plt.show()

def generate():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Generating on {device}...")
    
    # Load the model
    model = UNet(device=device).to(device)
    # Load the weights 
    try:
        model.load_state_dict(torch.load("models/ckpt.pt", map_location=device))
        print("Model loaded successfully!")
    except:
        print("Could not find model! Make sure 'models/ckpt.pt' exists.")
        return

    model.eval() 
    
    # Diffusion loop
    diffusion = Diffusion(img_size=64, device=device)
    
    sampled_images = diffusion.sample(model, n=9)
    
    plot_images(sampled_images)

if __name__ == '__main__':
    generate()