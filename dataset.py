from PIL import Image
from torch.utils.data import Dataset, DataLoader
import os
from itertools import islice
from torchvision import transforms
from skimage import color
import torch

'''
=== Dataset ===
1. Import images
2. Convert to LAB-space
3. Normalize them into the range of 0 to 1 (L) and -1 to +1 (A,B)
4. Split into L-channel (grayscale) as the input and AB-Channel as the target
'''

TEST_PATH = r"C:\Users\Admin\Documents\Datensätze\CelebA\Train"
TRAIN_PATH = r"C:\Users\Admin\Documents\Datensätze\CelebA\Test"

class ImageDataset(Dataset):

    def __init__(self, path, transform):
        self.path = path
        self.transform = transform

    def __len__(self):
        return len(os.listdir(self.path))

    def __getitem__(self, index):
        # Path of the image
        file_name = next(islice(os.scandir(self.path), index, index+1)).name
        image_path = os.path.join(self.path, file_name)

        # Load and processing
        image = Image.open(image_path) # 0-255
        image = self.transform(image) # 0.0 - 1.0

        # Convert to LAB-space and normalize the channels into the range of 0 to 1
        image = color.rgb2lab(image.permute(1,2,0)) # L (0-100); AB (-126 - +126)
        image = (image + [0, 0, 0]) / [100,128,128] # L (0-1) ; AB (-1 - +1)

        # Split in L and AB
        image_L = image[:,:,0]
        image_AB = image[:,:,1:]

        # Convert into the right format
        image_L = torch.from_numpy(image_L).unsqueeze(dim = 0).float()
        image_AB = torch.from_numpy(image_AB).permute(2,0,1).float()

        return image_L, image_AB
    
batch_size = 256
size = (224, 224)
transform = transforms.Compose([
    transforms.Resize(size),
    transforms.ToTensor(),
])

train_data = ImageDataset(TRAIN_PATH, transform = transform)
test_data = ImageDataset(TEST_PATH, transform = transform)

train_loader = DataLoader(train_data, batch_size = batch_size, shuffle = True)
test_loader = DataLoader(test_data, batch_size = batch_size, shuffle = True)