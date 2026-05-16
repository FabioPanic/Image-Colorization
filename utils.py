from PIL import Image
from torchvision import transforms
from skimage.color import rgb2lab, lab2rgb
import torch
import matplotlib.pyplot as plt
import numpy as np
import time
import itertools

def open_image(path, mode = 3):

    '''
    ==== Mode ===
    1: Load image
    2: Load image and convert to LAB-space
    3: Load image and convert to AE-format
    '''

    try:
        image = Image.open(path)
        image = transforms.Compose([
                    transforms.Resize((224,224)),
                    transforms.ToTensor(),
                    ]) (image)
    
    except FileNotFoundError:
        print("Pfad existiert nicht.")
        return

    if mode >= 2:
        image = rgb2lab(image.permute(1,2,0))
    
    if mode == 3:
        image = (image + [0, 0, 0]) / [100,128,128]

        image_L = image[:,:,0]
        image_AB = image[:,:,1:]

        image_L = torch.from_numpy(image_L).unsqueeze(dim = 0).unsqueeze(dim = 0).float()
        image_AB = torch.from_numpy(image_AB).permute(2,0,1).float()

        print("== Size == \n")
        print(f"L: {image_L.size()} | AB: {image_AB.size()}")
        return image_L, image_AB
    
    print(f"Size: {image.size()}")
    return image

def bin_function(num_bins = 18 ,function = "potenz", alpha = 3, show = False):

    '''
    === Color-Bins ===
    1. Create the color-bins for the A- and B-Channel
    2. Introduce non-linearity to focus more on colors with a higher frequency
        - "potenz": Power function with weight "alpha"
        - "tanh": Tangens-hyperbolicus
    "show": Visualize the distribution
    '''

    A_BIN, B_BIN = np.linspace(-1.0, 1.0, num_bins), np.linspace(-1.0, 1.0, num_bins)
    BIN = [A_BIN, B_BIN]

    if function == "potenz":
        alpha = alpha
        BIN = [np.sign(kernel) * np.abs(kernel) ** alpha for kernel in BIN]
    elif function == "tanh":
        BIN = [np.tanh(kernel) for kernel in BIN]
    elif function == None:
        pass
    
    if show:
        plt.plot(BIN[0], marker = "o")
        plt.suptitle("Verteilung der Bins")
        plt.show()
    
    BIN = torch.stack((torch.from_numpy(BIN[0]), torch.from_numpy(BIN[1])))

    return BIN # (num_bins,2)

def quantize_image(image_AB, bins, image_L = None):

    '''
    === Image-Quantization ===
    For visualization of the quantized images. 
    The targets will be created using the create_targets() function.
    '''

    quantized_AB = torch.clone(image_AB)
    batch_size = quantized_AB.size(0)

    for image in quantized_AB:
        for channel, bin in zip(image, bins):
            idx = np.absolute(channel[...,None] - bin).argmin(axis = -1)
            channel[:] = bin[idx]

    try:
        quantized_AB = torch.reshape(quantized_AB,(batch_size,2,56,56))
    except Exception as e:
        print(e)
        print(quantized_AB.size())

    if image_L is not None:
        original = torch.concatenate((image_L, image_AB), axis = 1)
        original = lab2rgb((original.permute(0,2,3,1).numpy() * [100,128,128])-[0,0,0])

        quantized = torch.concatenate((image_L, quantized_AB), axis = 1)
        quantized = lab2rgb((quantized.permute(0,2,3,1).numpy() * [100,128,128])-[0,0,0])

        _, axs = plt.subplots(1,2)
        axs[0].imshow(original[0])
        axs[0].set_title("Original")

        axs[1].imshow(quantized[0])
        axs[1].set_title("Quantisiert")

        plt.show()

    return quantized_AB

def create_targets(image_AB, bins, sigma = 5.0, k = 5): # k: k-next Neighbors

    '''
    === Creation of the CCN-targets ===
    1. Create discrete color-bins
    2. Use soft-encoding to represent each pixel by it's k-nearest-bins
    '''

    B, _, H, W = image_AB.shape # (B, H, W, C)
    Q = bins.shape[0] # (289, C)

    image_AB = image_AB.permute(0,2,3,1).reshape(-1,2) # (B * H * W, C)

    # Distance of each pixel to every bin
    dists = torch.cdist(image_AB, bins) # (B * H * W, 289)

    # Calculate the k-nearest neighbors
    knn_dist, knn_idx = torch.topk(
        dists, 
        k = k,
        dim = 1,
        largest = False
    )

    # Gaussian weights
    weights = torch.exp(-(knn_dist ** 2) / (2 * sigma ** 2))
    weights = weights / weights.sum(dim = 1, keepdim = True)

    target = torch.zeros(
        image_AB.shape[0], 
        Q,
    ).to(image_AB.device)

    target.scatter_(1, knn_idx, weights)
 
    target = target.reshape(B, H, W, Q).permute(0,3,1,2) # (B, Q, H, W) bzw. (256, 289, 56, 56)

    return target

def class_frequency(dataloader, bins, lam = 0.5):

    '''
    === Color-Frequency===
    1. Determine the occurrence of color-bins for each pixel in a given dataset.
    2. Calculate the weights for each color by a formula from the paper
    3. Save weights in a .txt file
    '''
    num_bins = len(bins[0])**2

    frequency = np.zeros(num_bins)

    st = time.time()
    for batch in itertools.chain.from_iterable(dataloader):
        _, image_AB = create_targets(batch, bins)
        frequency += np.bincount(image_AB.flatten(), minlength=num_bins)

    p = frequency / frequency.sum()
    print(f"Zeit: {time.time()-st: .2f}s")

    Q = num_bins
    weights = 1 / ((1 - lam) * p + lam / Q)
    weights = weights / weights.sum()

    with open("CelebA_Class_Weights.txt", "w") as f:
        for weight in weights:
            f.write(f"{weight}\n")

    return weights 