import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader

def get_data(args):
    # Resize to 64x64
    # Convert to Tensor
    # Normalize: (value - 0.5) / 0.5  -> Converts [0, 1] to [-1, 1]
    transforms_pipeline = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)) 
    ])

    # Load dataset
    dataset = torchvision.datasets.MNIST(
        root="./data", 
        train=True, 
        download=True, 
        transform=transforms_pipeline
    )

    # Create the loader
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    return dataloader

def save_images(images, path, **kwargs):
    """
    Helper to save a batch of images to drive.
    Un-normalize them ([-1, 1] -> [0, 1]) so OS can display them.
    """
    grid = torchvision.utils.make_grid(images, **kwargs)
    im = torchvision.transforms.ToPILImage()(grid)
    im.save(path)
