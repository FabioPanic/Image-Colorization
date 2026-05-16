import torch
from torch import nn, optim
from torch.nn import functional as F
import numpy as np
import matplotlib.pyplot as plt
from utils import bin_function, create_targets, open_image 
import time
from skimage.color import lab2rgb

'''
Based on: https://arxiv.org/pdf/1603.08511

=== Color Classification Network ===
Uses as classification approach by predicting the color for each pixel. 
The color-space (LAB) gets quantized into color bins that'll be used to
create the targets through a soft-encoding process. For the loss calculation 
we'll use cross entropy loss with additional weights for each color to 
rebalance the loss based on the rarity of the color.  
'''

class Model(nn.Module):

    def __init__(self, in_channels = 1, learning_rate = 0.001, output_size = (224,224),
                 dropout_rate = 0.2, activation_function = nn.ReLU(), temperature = 0.38):
        super().__init__()
        self.in_channels = in_channels
        self.learning_rate = learning_rate
        self.output_size = output_size
        self.dropout_rate = dropout_rate
        self.activation_function = activation_function
        self.device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else "cpu" # Acceleration if available
        self.downsample_size = (56,56)
        self.softmax = nn.Softmax(dim=1)
        self.temperature = temperature # To regulate the vibrance of colors

        # Feature extraction
        self.network = nn.Sequential(
                                    # 1. Layer
                                    nn.Conv2d(in_channels = self.in_channels, out_channels = 64, kernel_size = 3, stride = 1, padding = 1),
                                    self.activation_function,
                                    nn.Conv2d(in_channels = 64, out_channels = 64, kernel_size = 3, stride = 2, padding = 1),
                                    self.activation_function,
                                    nn.BatchNorm2d(64),
                                    nn.Dropout2d(self.dropout_rate),

                                    # 2. Layer
                                    nn.Conv2d(in_channels = 64, out_channels = 128, kernel_size = 3, stride = 1, padding = 1),
                                    self.activation_function,
                                    nn.Conv2d(in_channels = 128, out_channels = 128, kernel_size = 3, stride = 2, padding = 1),
                                    self.activation_function,
                                    nn.BatchNorm2d(128),
                                    nn.Dropout2d(self.dropout_rate),

                                    # 3. Layer
                                    nn.Conv2d(in_channels = 128, out_channels = 256, kernel_size = 3, stride = 1, padding = 1),
                                    self.activation_function,
                                    nn.Conv2d(in_channels = 256, out_channels = 256, kernel_size = 3, stride = 2, padding = 1),
                                    self.activation_function,
                                    nn.BatchNorm2d(256),
                                    nn.Dropout2d(self.dropout_rate),

                                    # 4. Layer
                                    nn.Conv2d(in_channels = 256, out_channels = 512, kernel_size = 3, stride = 1, padding = 1),
                                    self.activation_function,
                                    nn.Conv2d(in_channels = 512, out_channels = 512, kernel_size = 3, stride = 1, padding = 1),
                                    self.activation_function,
                                    nn.BatchNorm2d(512),
                                    nn.Dropout2d(self.dropout_rate),

                                    # 5. Layer
                                    nn.Conv2d(in_channels = 512, out_channels = 512, kernel_size = 3, stride = 1, padding = 1),
                                    self.activation_function,
                                    nn.Conv2d(in_channels = 512, out_channels = 512, kernel_size = 3, stride = 1, padding = 1),
                                    self.activation_function,
                                    nn.BatchNorm2d(512),
                                    nn.Dropout2d(self.dropout_rate),

                                    # 6. Layer
                                    nn.Conv2d(in_channels = 512, out_channels = 512, kernel_size = 3, stride = 1, padding = 1),
                                    self.activation_function,
                                    nn.Conv2d(in_channels = 512, out_channels = 512, kernel_size = 3, stride = 1, padding = 1),
                                    self.activation_function,
                                    nn.BatchNorm2d(512),
                                    nn.Dropout2d(self.dropout_rate),

                                    # 7. Layer
                                    nn.Conv2d(in_channels = 512, out_channels = 512, kernel_size = 3, stride = 1, padding = 1),
                                    self.activation_function,
                                    nn.Conv2d(in_channels = 512, out_channels = 512, kernel_size = 3, stride = 1, padding = 1),
                                    self.activation_function,
                                    nn.BatchNorm2d(512),
                                    nn.Dropout2d(self.dropout_rate),

                                    # 8. Layer
                                    nn.Softmax(dim = 1),
                                    nn.Upsample(scale_factor=2, mode="bilinear"),
                                    nn.Conv2d(in_channels = 512, out_channels = 256, kernel_size = 3, stride = 1, padding = 1),
                                    self.activation_function,
                                    nn.Conv2d(in_channels = 256, out_channels = 256, kernel_size = 3, stride = 1, padding = 1),
                                    self.activation_function,
                                    nn.BatchNorm2d(256),
                                    nn.Dropout2d(self.dropout_rate),                                    
        )

        # Classification
        self.classification = nn.Conv2d(in_channels = 256, out_channels = 289, kernel_size = 1)

        # Weights for every color-class based on the frequency in the given dataset (Celeb A)
        with open("CelebA_Class_Weights.txt", "r") as f:
            class_weights = list(map(float,f.readlines()))
        self.class_weights = torch.tensor(class_weights, dtype=torch.float32).to(self.device)

        # Partition the AB-Channels evenly into num_bins under the given function
        self.color_bins = bin_function(function="potenz", alpha = 2, num_bins=17)
        # Create the bins for the quantization of AB-Channels
        self.color_bins = torch.tensor([[a,b] for a in self.color_bins[0] for b in self.color_bins[1]], dtype=torch.float).to(self.device)

        self.optimizer = optim.Adam(self.parameters(), lr = self.learning_rate)
        self.history = {"Train Loss": [], 
                        "Val Loss": []
                        }
        
        print("Modell erstellt!")
        print(f"Aktuelle Beschleunigung: {self.device}")

    def forward(self,x):
        x = self.network(x)
        x = self.classification(x)
        return x
    
    def __compute_loss(self, targets, logits):
            # Compute the loss 

            # Softmax the logits
            log_probs = F.log_softmax(logits, dim = 1)

            # Compute the soft cross entropy 
            loss_per_px = -(targets * log_probs).sum(dim = 1) # (256, 56, 56)

            target_idx = torch.argmax(targets, dim = 1) # (256, 56, 56)

            # Weight the pixels
            pixel_weights = self.class_weights[target_idx]

            # Weighted loss
            loss = (loss_per_px * pixel_weights).mean()

            return loss

    def train_step(self, batch):
        self.optimizer.zero_grad()

        image_L, image_AB = batch

        # Shrink to output of the network (56, 56)
        image_AB = F.interpolate(
           image_AB,
           size = self.downsample_size,
           mode = "bilinear",
           align_corners = False
        )

        image_L = image_L.to(self.device)
        image_AB = image_AB.to(self.device)

        # Create the targets for the classification by quanitization
        targets = create_targets(image_AB, self.color_bins) # (B, Q, H, W) | (256, 289, 56, 56)

        # Forward the L-Channel (grayscale)
        logits = self.forward(image_L) # (256, 289, 56, 56)

        # Compute loss of target and output of network
        loss = self.__compute_loss(targets, logits)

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
            for batch in train_loader:
                loss = self.train_step(batch)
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
            for image_L, image_AB in testloader:

                image_AB = F.interpolate(
                    image_AB,
                    size = self.downsample_size,
                    mode = "bilinear",
                    align_corners = False
                ).to(self.device)

                targets = create_targets(image_AB, self.color_bins)

                image_L = image_L.to(self.device)

                logits = self.forward(image_L)

                loss = self.__compute_loss(targets, logits)

                total_loss += loss
                num_batches += 1
        
        self.train()
        # Average loss per batch
        return total_loss / num_batches
    
    def show_colorization(self, dataloader):
        # Visualize the colorized images
        batch = next(iter(dataloader))
        image_L, image_AB = batch
        image_L = image_L[:3]
        image_AB = image_AB[:3]

        # Concatenate channels of the original and convert to RGB
        original = torch.concatenate((image_L, image_AB), axis = 1)
        original = lab2rgb((original.permute(0,2,3,1).numpy() * [100,128,128])-[0,0,0])

        with torch.no_grad():
            logits = self.forward(image_L.to(self.device))

        # Regulate saturation with the temperature-parameter
        probs = self.softmax(logits / self.temperature)
        # Weighted sum of the color-bins per pixel with einsum-notation
        output = torch.einsum("BQHW, QC -> BCHW", probs, self.color_bins)

        output = F.interpolate(
            output,
            size = self.output_size,
            mode = "bilinear",
            align_corners=False
        )

        # Concatenate colorization channels 
        output = torch.concatenate((image_L, output.to("cpu")), axis = 1)
        # Convert to RGB
        output = lab2rgb((output.permute(0,2,3,1).detach().numpy() * [100,128,128])-[0,0,0])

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
    
    def colorize_image(self,path):
        image = open_image(path, mode = 1)
        image_L, _ = open_image(path, mode = 3)

        with torch.no_grad():
            logits = self.forward(image_L.to(self.device))
        
        probs = self.softmax(logits / self.temperature)

        output = torch.einsum("BQHW, QC -> BCHW", probs, self.color_bins)
        
        output = F.interpolate(
            output,
            size = self.output_size,
            mode = "bilinear",
            align_corners=False
        )

        # Concatenate colorization channels 
        output = torch.concatenate((image_L, output.to("cpu")), axis = 1)
        # Convert to RGB
        output = lab2rgb((output.permute(0,2,3,1).detach().numpy() * [100,128,128])-[0,0,0])

        # Visualize the colorized images
        _, axs = plt.subplots(1,2, figsize = (10,10))
        axs[0].imshow(image.permute(1,2,0))
        axs[0].set_title(f"Original")
        axs[0].axis("off")

        axs[1].imshow(output[0])
        axs[1].set_title(f"Kolorierung")
        axs[1].axis("off")

        plt.tight_layout()
        plt.show()
    
    def train_curves(self):
        # Plot curves of the computed loss per epoch

        _, axs = plt.subplots(1,1)
        axs.plot(np.arange(1, len(self.history["Train Loss"])+1), self.history["Train Loss"], color = "b", label = "Training Loss")
        axs.plot(np.arange(1,len(self.history["Val Loss"])+1), self.history["Val Loss"], color = "g", label = "Validation Loss")
        axs.set_title("Training Loss")
        axs.set_xlabel("Epochen")
        axs.set_ylabel("Loss")
        axs.set_xticks(np.arange(1, len(self.history["Train Loss"])+1))
        axs.legend()

        plt.show()
    
    def save_model(self, path, name):
        torch.save({"CCN state dict": self.state_dict(),
                    "History": self.history,
                    "Hyperparameter":{
                        "input channels": self.in_channels,
                        "learning rate": self.learning_rate,
                        "classes": self.color_bins[0] * self.color_bins[1]
                        }
                    }, rf"{path}\{name}.pt")
        print(f"Modell wurde in {path} abgespeichert.")

    def load_model(self, path):
        model_state_dict = torch.load(path, map_location = torch.device("cpu"))
        self.load_state_dict(model_state_dict["CCN state dict"])
        self.history = model_state_dict["History"]
        print(f"Modell geladen von {path}")
        self.eval()