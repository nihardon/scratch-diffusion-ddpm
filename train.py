import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from utils import get_data, save_images
from unet import UNet
from diffusion import Diffusion

# Standard settings for a small MNIST model
args = type('', (), {})() 
args.batch_size = 12
args.image_size = 64      
args.dataset_path = r"./data"
if torch.cuda.is_available():
    args.device = "cuda"
elif torch.backends.mps.is_available():
    args.device = "mps"
else:
    args.device = "cpu"
args.lr = 3e-4            
args.epochs = 1           

def train(args):
    # Save results
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    
    # Load data
    dataloader = get_data(args)
    
    # Load model
    model = UNet(device=args.device).to(args.device)
    
    # Load optimizer
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    
    # Mean Squared Error
    mse = nn.MSELoss()
    
    # Load physics engine
    diffusion = Diffusion(img_size=args.image_size, device=args.device)
    
    print(f"Starting training on {args.device}...")

    for epoch in range(args.epochs):
        pbar = tqdm(dataloader)
        
        for i, (images, _) in enumerate(pbar):
            # Get data
            images = images.to(args.device)
            
            # For each image, pick a random time t between 1 and 1000
            t = diffusion.sample_timesteps(images.shape[0]).to(args.device)
            
            # x_t is the noisy image, noise is the target answer
            x_t, noise = diffusion.noise_images(images, t)
            
            # Model looks at the noisy image x_t and the time t
            predicted_noise = model(x_t, t)
            
            # Calculate loss
            loss = mse(noise, predicted_noise)
            
            # Backprop
            optimizer.zero_grad() 
            loss.backward()       
            optimizer.step()      
            
            pbar.set_description(f"Epoch {epoch+1} | Loss: {loss.item():.4f}")

        torch.save(model.state_dict(), os.path.join("models", f"ckpt.pt"))
        print(f"Saved model to models/ckpt.pt")

if __name__ == '__main__':
    train(args)