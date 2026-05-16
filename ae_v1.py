import torch
from torch import nn, optim
import time
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from skimage import color

'''
=== Autoencoder V1 ===
- Receives L-Channel (grayscale) as input
- Outputs a tensor of the shape (B,2,H,W) that will represent the AB-channels 
- Loss is computed by comparing the output with the AB-channels of the original image
- Encoder and Decoder each consist of 5 Layers
'''

class Encoder(nn.Module):
    
    def __init__(self, conv_layer = [64,128,256,512,512], in_channels = 1, negative_slop = 0.2,
                 input_size = (224,224), dropout_rate = 0.2):
        super().__init__()
        self.encoder_layer = conv_layer
        self.in_channels = in_channels
        self.dropout_rate = dropout_rate
        self.input_size = list(input_size)
        self.negative_slop = negative_slop
        self.activation_func = nn.LeakyReLU(negative_slope=self.negative_slop)

        self.network = nn.Sequential(
                                    # 1. Layer
                                    nn.Conv2d(in_channels = 1, out_channels = self.encoder_layer[0], 
                                    kernel_size  = 3, stride = 1, padding = 1),
                                    self.activation_func,
                                    nn.Conv2d(in_channels=self.encoder_layer[0], out_channels = self.encoder_layer[0],
                                    kernel_size = 3, stride = 2, padding = 1),
                                    self.activation_func,
                                    nn.BatchNorm2d(self.encoder_layer[0]),
                                    nn.Dropout(self.dropout_rate),

                                    # 2. Layer
                                    nn.Conv2d(in_channels = self.encoder_layer[0], out_channels = self.encoder_layer[1], 
                                    kernel_size  = 3, stride = 1, padding = 1),
                                    self.activation_func,
                                    nn.Conv2d(in_channels=self.encoder_layer[1], out_channels = self.encoder_layer[1],
                                    kernel_size = 3, stride = 2, padding = 1),
                                    self.activation_func,
                                    nn.BatchNorm2d(self.encoder_layer[1]),
                                    nn.Dropout(self.dropout_rate),

                                    # 3. Layer
                                    nn.Conv2d(in_channels = self.encoder_layer[1], out_channels = self.encoder_layer[2], 
                                    kernel_size  = 3, stride = 1, padding = 1),
                                    self.activation_func,
                                    nn.Conv2d(in_channels=self.encoder_layer[2], out_channels = self.encoder_layer[2],
                                    kernel_size = 3, stride = 2, padding = 1),
                                    self.activation_func,
                                    nn.BatchNorm2d(self.encoder_layer[2]),
                                    nn.Dropout(self.dropout_rate),

                                    # 4. Layer
                                    nn.Conv2d(in_channels = self.encoder_layer[2], out_channels = self.encoder_layer[3], 
                                    kernel_size  = 3, stride = 1, padding = 1),
                                    self.activation_func,
                                    nn.Conv2d(in_channels=self.encoder_layer[3], out_channels = self.encoder_layer[3],
                                    kernel_size = 3, stride = 2, padding = 1),
                                    self.activation_func,
                                    nn.BatchNorm2d(self.encoder_layer[3]),
                                    nn.Dropout(self.dropout_rate),

                                    # 5. Layer
                                    nn.Conv2d(in_channels = self.encoder_layer[3], out_channels = self.encoder_layer[4], 
                                    kernel_size  = 3, stride = 1, padding = 1),
                                    self.activation_func,
                                    nn.Conv2d(in_channels=self.encoder_layer[4], out_channels = self.encoder_layer[4],
                                    kernel_size = 3, stride = 2, padding = 1),
                                    self.activation_func,
                                    nn.BatchNorm2d(self.encoder_layer[4]),
                                    nn.Dropout(self.dropout_rate),
                                    )
    
    def forward(self, x):
        x = self.network(x)

        return x

class Decoder(nn.Module):
    
    def __init__(self, conv_layer = [512,256,128,64,32,2], stride = [2,2,2], 
                 padding = [1,1,1], kernel_size = [3,3,3], output_size = (224,224),
                 dropout_rate = 0.2, negative_slop = 0.2):
        super().__init__()
        self.decoder_layer = conv_layer
        self.stride = stride
        self.padding = padding
        self.kernel_size = kernel_size
        self.output_size = output_size
        self.dropout_rate = dropout_rate
        self.negative_slop = negative_slop
        self.activation_function = nn.LeakyReLU(negative_slope=self.negative_slop)

        self.network = nn.Sequential(
                                    # 1. Layer
                                    nn.Conv2d(in_channels = self.decoder_layer[0], out_channels = self.decoder_layer[1], 
                                              kernel_size  = 3, stride = 1, padding = 1),
                                    self.activation_function,
                                    nn.ConvTranspose2d(in_channels=self.decoder_layer[1], out_channels = self.decoder_layer[1],
                                                       kernel_size = 3, stride = 2, padding = 0),
                                    nn.Conv2d(in_channels = self.decoder_layer[1], out_channels = self.decoder_layer[1], 
                                              kernel_size  = 3, stride = 1, padding = 1),
                                    self.activation_function,

                                    # 2. Layer
                                    nn.Conv2d(in_channels = self.decoder_layer[1], out_channels = self.decoder_layer[2], 
                                              kernel_size  = 3, stride = 1, padding = 1),
                                    self.activation_function,
                                    nn.ConvTranspose2d(in_channels=self.decoder_layer[2], out_channels = self.decoder_layer[2],
                                                       kernel_size = 3, stride = 2, padding = 1),
                                    nn.Conv2d(in_channels = self.decoder_layer[2], out_channels = self.decoder_layer[2], 
                                              kernel_size  = 3, stride = 1, padding = 1),
                                    self.activation_function,

                                    # 3. Layer
                                    nn.Conv2d(in_channels = self.decoder_layer[2], out_channels = self.decoder_layer[3], 
                                              kernel_size  = 3, stride = 1, padding = 1),
                                    self.activation_function,
                                    nn.ConvTranspose2d(in_channels=self.decoder_layer[3], out_channels = self.decoder_layer[3],
                                                       kernel_size = 3, stride = 2, padding = 1),
                                    nn.Conv2d(in_channels = self.decoder_layer[3], out_channels = self.decoder_layer[3], 
                                              kernel_size  = 3, stride = 1, padding = 1),
                                    self.activation_function,

                                    # 4. Layer
                                    nn.Conv2d(in_channels = self.decoder_layer[3], out_channels = self.decoder_layer[4], 
                                              kernel_size  = 3, stride = 1, padding = 1),
                                    self.activation_function,
                                    nn.ConvTranspose2d(in_channels=self.decoder_layer[4], out_channels = self.decoder_layer[4],
                                                       kernel_size = 3, stride = 2, padding = 1),
                                    nn.Conv2d(in_channels = self.decoder_layer[4], out_channels = self.decoder_layer[4], 
                                              kernel_size  = 3, stride = 1, padding = 1),
                                    self.activation_function,

                                    # 5. Layer
                                    nn.Conv2d(in_channels = self.decoder_layer[4], out_channels = self.decoder_layer[5], 
                                              kernel_size  = 3, stride = 1, padding = 1),
                                    self.activation_function,
                                    nn.ConvTranspose2d(in_channels=self.decoder_layer[5], out_channels = self.decoder_layer[5],
                                                       kernel_size = 3, stride = 2, padding = 1),
                                    nn.Conv2d(in_channels = self.decoder_layer[5], out_channels = self.decoder_layer[5], 
                                              kernel_size  = 3, stride = 1, padding = 1),
                                    nn.Tanh(),
                                    )
        
    def forward(self, x):
        x = self.network(x)
        x = x[:, :, :224, :224] # Trim to match input size

        return x

class AutoEncoder(nn.Module):
    
    def __init__(self, learning_rate = 0.001, input_size = (224,224), in_channels = 1, dropout_rate = 0.2):
        super().__init__()
        # Initialize the Encoder
        self.encoder = Encoder(in_channels = in_channels, input_size = input_size, dropout_rate = dropout_rate)
        
        # Initialize the Decoder        
        self.decoder = Decoder(output_size = input_size, dropout_rate = dropout_rate)
        
        self.device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else "cpu" # Acceleration if available
        self.learning_rate = learning_rate
        self.optimizer = optim.Adam(self.parameters(), lr = learning_rate)
        self.loss_function = nn.MSELoss()

        # Save the results
        self.history = {"Train Loss": [],
                        "Val Loss": [],
                        "Rekonstruktionsfehler": []
                        }
        
        print(f"Aktuelle Beschleunigung: {self.device}")
        print("Modell erstellt")
        
    def forward(self,x):

        latent = self.encoder.forward(x)
        reconstruction = self.decoder.forward(latent)

        return latent, reconstruction
    
    def train_step(self, features, labels):
        self.optimizer.zero_grad()

        features = features.to(self.device)
        labels = labels.to(self.device)

        _, reconstruction = self.forward(features)

        # Compute loss by comparing colorization with original
        loss = self.loss_function(reconstruction, labels) * features.size(0)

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

                _, reconstruction = self.forward(features)
                loss = self.loss_function(reconstruction, labels) * features.size(0)
                total_loss += loss
                num_batches += 1
        
        self.train()
        # Average loss per batch
        return total_loss / num_batches
    
    def visualize_latent_space(self, testloader):
        # Visualize encoded images from the latent space
        self.eval()
        features, _ = next(iter(testloader))
        with torch.no_grad():
            latents, _  = self.forward(features)
        latents = iter(latents[0,:9])

        _, axs = plt.subplots(3,3)
        for i in range(3):
            for j in range(3):
                axs[i,j].imshow(next(latents), cmap = "Grays")
                axs[i,j].axis("off")
        plt.suptitle("Feature Maps aus dem latenten Raum")
        plt.show()

    def show_colorization(self, trainloader):
        # Visualize the colorized images
        batch = next(iter(trainloader))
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
            _, reconstruction = self.forward(features.to(self.device))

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
    
    def tsne_latent_space(self, testloader, num_samples = 500, perplexity = 50, 
                          learning_rate = 200, max_iter = 1000, dims = 2, 
                          random_state = 42, n_iter_without_progress = 300):
        # Visualize the latent space by reducing it to two dimensions via t-SNE
        self.eval()

        latent_outputs = []
        with torch.no_grad():
            for features, _ in testloader:
                if num_samples <= 0: break
                latent, _= self.forward(features.to(self.device))
                latent_outputs.append(torch.flatten(latent.cpu(), start_dim= 1))
                num_samples -= testloader.batch_size

        # num_samples encoded images from the latent space
        latent_outputs = np.concatenate(latent_outputs, axis = 0)

        st = time.time()
        # Reduced to dims dimensions
        tsne = TSNE(perplexity = perplexity, learning_rate = learning_rate, 
                    max_iter = max_iter, n_components = dims, random_state = random_state,
                    n_iter_without_progress = n_iter_without_progress)
        tsne_result = tsne.fit_transform(latent_outputs)
        print(f"t-SNE fertig in {time.time() - st : .2f}s\nKL: {tsne.kl_divergence_}\nIterationen: {tsne.n_iter_}")

        # Plot the dims-dimensional distribution
        _, axs = plt.subplots(1, figsize = (7,7))
        scatter = axs.scatter(tsne_result[:,0], tsne_result[:,1], alpha = .8, cmap = "tab10")
        axs.set_xlabel("Dimension 1")
        axs.set_ylabel("Dimension 2")
        axs.set_title(f"t-SNE für {latent_outputs.shape[0]} Bilder")
        handles, _ = scatter.legend_elements()
        axs.legend(handles, np.arange(0,9), title = "Klassen", loc = 0)

        plt.show()

    def print_parameters(self):
        # Print model parameters
        print("== Modell Paramter ==")
        print(f"Verlustfunktion: {self.loss_function} | Aktivierungsfunktion: {self.encoder.activation_func} | Optimizer = {self.optimizer}")
        print(f"Latente Dimensionen: {self.encoder.latent_dim} | Lernrate: {self.learning_rate} | Aktuelle Beschleunigung: {self.device}")
        print(f"Econder Layer: {self.encoder.encoder_layer} | Decoder Layer: {self.decoder.decoder_layer}")
        print(f"Encoder: {self.encoder.network}")
        print(f"Decoder: {self.decoder.network}")

    def save_model(self, path, name):
        torch.save({"AE state dict": self.state_dict(), 
                    "History": self.history,
                    "Hyperparameter":{
                        "input channels": self.encoder.in_channels,
                        "latent dim": self.encoder.latent_dim,
                        "learning rate": self.learning_rate,
                        "encoder layer": self.encoder.encoder_layer,
                        "decoder layer": self.decoder.decoder_layer
                        }
                    }, rf"{path}\{name}.pt")
        print(f"Modell wurde in {path} abgespeichert.")

    def load_model(self, path):
        model_state_dict = torch.load(path, map_location = torch.device("cpu"))
        self.load_state_dict(model_state_dict["AE state dict"])
        self.history = model_state_dict["History"]
        print(f"Modell geladen von {path}")
        self.eval()