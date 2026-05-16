import torch
from torch import nn, optim
import time
from skimage import color
import matplotlib.pyplot as plt
import numpy as np

'''
=== Autoencoder V2 ===
- Receives L-Channel (grayscale) as input.
- Outputs a tensor of the shape (B,2,H,W) that will represent the AB-channels 
- Loss is computed by comparing the output with the AB-channels of the original image 
'''

class AutoEncoder(nn.Module):

    def __init__(self, learning_rate = 10e-4):
        super().__init__()
        self.learning_rate = learning_rate

        self.encoder = nn.Sequential(
            # 1. Layer
            nn.Conv2d(in_channels = 1, out_channels = 64, stride = 2 ,kernel_size = 3),
            nn.ReLU(),

            # 2. Layer
            nn.Conv2d(in_channels = 64, out_channels = 128, kernel_size = 3),
            nn.ReLU(),

            # 3. Layer
            nn.Conv2d(in_channels = 128, out_channels = 128, stride = 2, kernel_size = 3),
            nn.ReLU(),

            # 4. Layer
            nn.Conv2d(in_channels = 128, out_channels = 256, kernel_size = 3),
            nn.ReLU(),

            # 5. Layer
            nn.Conv2d(in_channels = 256, out_channels = 256, stride = 2, kernel_size = 3),
            nn.ReLU(),

            # 6. Layer
            nn.Conv2d(in_channels = 256, out_channels = 512, kernel_size = 3),
            nn.ReLU(),

            # 7. Layer
            nn.Conv2d(in_channels = 512, out_channels = 512, kernel_size = 3),
            nn.ReLU(),

            # 8. Layer
            nn.Conv2d(in_channels = 512, out_channels = 256, kernel_size = 3),
            nn.ReLU(),
        )

        self.decoder = nn.Sequential(
            # 1. Layer
            nn.Conv2d(in_channels = 256, out_channels = 128, kernel_size = 3, padding = 0),
            nn.ReLU(),
            nn.Upsample(scale_factor = (2,2)),

            # 2. Layer
            nn.Conv2d(in_channels = 128, out_channels = 64, kernel_size = 3, padding = 0),
            nn.ReLU(),

            # 3. Layer
            nn.Conv2d(in_channels = 64, out_channels = 32, kernel_size = 3, padding = 0),
            nn.ReLU(),
            nn.Upsample(scale_factor = (2,2)),

            # 4. Layer
            nn.Conv2d(in_channels = 32, out_channels = 16, kernel_size = 3, padding = 0),
            nn.ReLU(),
            nn.Upsample(scale_factor = (2,2)),

            # 5. Layer
            nn.Conv2d(in_channels = 16, out_channels = 2, kernel_size = 3, padding = 0),
            nn.Tanh(),
            nn.Upsample(scale_factor = (2,2))
        )

        self.optimizer = optim.Adam(self.parameters(), lr = self.learning_rate)
        self.loss = nn.MSELoss()
        self.device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else "cpu" # Acceleration if available

        # Save the results
        self.history = {"Train Loss": [],
                        "Val Loss": [],
                        "Rekonstruktionsfehler": []
                        }

        print("Modell erstellt!")
        print(f"Aktuelle Beschleunigung: {self.device}")

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        x = x[:,:,:224,:224] # Trim to match input size 

        return x
    
    def train_step(self, features, labels):
        self.optimizer.zero_grad()

        features = features.to(self.device)
        labels = labels.to(self.device)

        reconstruction = self.forward(features)

        # Compute loss by comparing colorization with original
        loss = self.loss(reconstruction, labels) * features.size(0)

        loss.backward()
        self.optimizer.step()

        return loss

    def train_model(self, train_loader, val_loader, num_epochs = 5):
        print("Training startet...")
        total_time = 0
        for epoch in range(1,num_epochs+1):
            self.train()
            st = time.time()
            total_train_loss = 0.0
            num_batches = 0
            for features, labels in train_loader:
                loss = self.train_step(features, labels)
                total_train_loss += loss
                num_batches += 1

            # Validate every epoch
            if val_loader is not None:
                val_loss = self.evaluate(val_loader)

            # Average loss per batch
            avg_total_loss = total_train_loss / num_batches
            self.history["Train Loss"].append(avg_total_loss.detach().cpu())
            self.history["Val Loss"].append(val_loss.detach().cpu())

            epoch_time = time.time() - st
            total_time += epoch_time

            # Print epoch statistics
            print(f"{epoch} / {num_epochs} Epochen | Train Loss: {avg_total_loss: .5f} | Val Loss: {val_loss: .5f} | Zeit: {epoch_time : .2f}s")

        print(f"Training fertig in {total_time : .2f}s mit {num_epochs} Epochen.")

    def evaluate(self, testloader): 
        # Validate training on different data    
        self.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for features, labels in testloader:

                features = features.to(self.device)
                labels = labels.to(self.device)

                reconstruction = self.forward(features)
                loss = self.loss(reconstruction, labels) * features.size(0)
                total_loss += loss
                num_batches += 1
        
        self.train()
        # Average loss per batch
        return total_loss / num_batches
    
    def show_colorization(self, dataloader):
        # Visualize the colorized images
        batch = next(iter(dataloader))
        features, labels = batch
        features = features[:3]
        labels = labels[:3]

        # Concatenate channels of the original and convert to RGB
        original = torch.concatenate((features, labels), axis = 1)
        original = color.lab2rgb((original.permute(0,2,3,1).numpy() * [100,128,128])-[0,0,0])

        print("====Original=====")
        print(f"L: {torch.max(features).item(),torch.min(features).item()}")
        print(f"AB: {torch.max(labels).item(),torch.min(labels).item()}")

        with torch.no_grad():
            reconstruction = self.forward(features.to(self.device))

        # Concatenate colorization channels 
        output = torch.concatenate((features, reconstruction.to("cpu")), axis = 1)
        # Convert to RGB
        output = color.lab2rgb((output.permute(0,2,3,1).detach().numpy() * [100,128,128])-[0,0,0])

        print("====Rekonstruiert=====")
        print(f"AB: {torch.max(reconstruction).item(),torch.min(reconstruction).item()}")

        # Plot original image and it's colorization
        _, axs = plt.subplots(2,3, figsize = (10,10))
        for i in range(3):
            axs[0,i].imshow(original[i])
            axs[0,i].set_title(f"Original {i+1}")
            axs[0,i].axis("off")

            axs[1,i].imshow(output[i])
            axs[1,i].set_title(f"Kolorierung {i+1}")
            axs[1,i].axis("off")

        plt.tight_layout()
        plt.show()
    
    def train_curves(self):
        # Plot curves of the computed loss per epoch

        _, axs = plt.subplots(1,1)
        axs.plot(np.arange(1, len(self.history["Train Loss"])+1), self.history["Train Loss"], color = "b", label = "Training Loss")
        axs.plot(np.arange(1,len(self.history["Val Loss"])+1), self.history["Val Loss"], color = "g", label = "Val Loss")
        axs.set_title("Training Loss")
        axs.set_xlabel("Epochen")
        axs.set_ylabel("Loss")
        axs.set_xticks(np.arange(1, len(self.history["Train Loss"])+1))
        axs.legend()

        plt.show()
    
    def save_model(self, path, name):
        torch.save({"AE state dict": self.state_dict(), 
                    "History": self.history,
                    "Hyperparameter":{
                        "learning rate": self.learning_rate,
                        }
                    }, rf"{path}\{name}.pt")
        print(f"Modell wurde in {path} abgespeichert.")

    def load_model(self, path):
        model_state_dict = torch.load(path, map_location = torch.device("cpu"))
        self.load_state_dict(model_state_dict["AE state dict"])
        self.history = model_state_dict["History"]
        print(f"Modell geladen von {path}")
        self.eval()