import torch
import torch.nn.functional as F

class Diffusion:
    def __init__(self, noise_steps=1000, beta_start=1e-4, beta_end=0.02, img_size=64, device="cpu"):
        self.noise_steps = noise_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.img_size = img_size
        self.device = device
        
        # Prepare the noise schedule
        self.beta = self.prepare_noise_schedule().to(device)
        
        # Calculate alpha
        self.alpha = 1.0 - self.beta
        
        # Calculate cumulative alphas
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

    def prepare_noise_schedule(self):
        return torch.linspace(self.beta_start, self.beta_end, self.noise_steps)

    def noise_images(self, x, t):
        """
        Takes a batch of images x and a batch of timesteps t.
        Returns the noisy version of those images at step t.
        """
        # Get the specific alpha_hat for the requested timestep t
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None, None, None]
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t])[:, None, None, None]
        
        # Generate random noise
        epsilon = torch.randn_like(x)
        
        # x_t = (Signal * x_0) + (Noise * epsilon)
        return sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * epsilon, epsilon
    
    def sample_timesteps(self, n):
        """
        Generates n random integers between 1 and noise_steps.
        """
        return torch.randint(low=1, high=self.noise_steps, size=(n,))
    
    def sample(self, model, n):
        """
        The Reverse Process: Start with noise, remove it step-by-step.
        """
        print(f"Sampling {n} images...")
        model.eval()
        with torch.no_grad():
            # Start with pure noise
            x = torch.randn((n, 1, self.img_size, self.img_size)).to(self.device)
            
            # Loop backwards from 999 down to 0
            from tqdm import tqdm
            for i in tqdm(reversed(range(1, self.noise_steps)), position=0):
                t = (torch.ones(n) * i).long().to(self.device) # Create batch of timestep i
                
                # Predict the noise
                predicted_noise = model(x, t)
                
                # Get the physics variables for this timestep
                alpha = self.alpha[t][:, None, None, None]
                alpha_hat = self.alpha_hat[t][:, None, None, None]
                beta = self.beta[t][:, None, None, None]
                
                # Subtract the noise 
                if i > 1:
                    noise = torch.randn_like(x) 
                else:
                    noise = torch.zeros_like(x) 
                
                x = (1 / torch.sqrt(alpha)) * (x - ((1 - alpha) / (torch.sqrt(1 - alpha_hat))) * predicted_noise) + torch.sqrt(beta) * noise
                
        model.train()
        return x
