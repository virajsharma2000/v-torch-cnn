import torch.nn as nn
import torch
import torch.optim as optim
from torchvision import transforms 
from datasets import load_dataset
from PIL import Image

class Colorizer(nn.Module):
 def __init__(self):
  super().__init__()
  self.colorizer = nn.Sequential(
   nn.Conv2d(in_channels = 1, out_channels = 10, padding = 1, kernel_size = 3),
   nn.BatchNorm2d(10),
   nn.LeakyReLU(),
   nn.Conv2d(in_channels = 10, out_channels = 20, padding = 1, kernel_size = 3),
   nn.BatchNorm2d(20),
   nn.LeakyReLU(),
   nn.Conv2d(in_channels = 20, out_channels = 30, padding = 1, kernel_size = 3),
   nn.BatchNorm2d(30),
   nn.LeakyReLU(),
   nn.Conv2d(in_channels = 30, out_channels = 40, padding = 1, kernel_size = 3),
   nn.BatchNorm2d(40),
   nn.LeakyReLU(),
   nn.Conv2d(in_channels = 40, out_channels = 30, padding = 1, kernel_size = 3),
   nn.BatchNorm2d(30),
   nn.LeakyReLU(),
   nn.Conv2d(in_channels = 30, out_channels = 20, padding = 1, kernel_size = 3),
   nn.BatchNorm2d(20),
   nn.LeakyReLU(),
   nn.Conv2d(in_channels = 20, out_channels = 40, padding = 1, kernel_size = 3),
   nn.BatchNorm2d(40),
   nn.LeakyReLU(),
   nn.Conv2d(in_channels = 40, out_channels = 20, padding = 1, kernel_size = 3),
   nn.BatchNorm2d(20),
   nn.LeakyReLU(),
   nn.Conv2d(in_channels = 20, out_channels = 30, padding = 1, kernel_size = 3),
   nn.BatchNorm2d(30),
   nn.LeakyReLU(),
   nn.Conv2d(in_channels = 30, out_channels = 20, padding = 1, kernel_size = 3),
   nn.BatchNorm2d(20),
   nn.LeakyReLU(),
   nn.Conv2d(in_channels = 20, out_channels = 10, padding = 1, kernel_size = 3),
   nn.BatchNorm2d(10),
   nn.LeakyReLU(),
   nn.Conv2d(in_channels = 10, out_channels = 3, padding = 1, kernel_size = 3),
   )
  
 def forward(self, x):
  return self.colorizer(x)


#ds = load_dataset("lansinuote/gen.1.celeba")["train"]
#ds.shuffle(seed = 46)

# Use a device-agnostic approach
ds = load_dataset("lansinuote/gen.1.celeba")['train']
ds.shuffle(seed = 46)
ds = ds[:100]

#ds['image'][1].resize((50, 50)).show()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Colorizer().to(device = device)
model.eval()
model.load_state_dict(torch.load('/home/yash/code/v-torch-cnn/colorizer_weights.pth'))
transform1 = transforms.Compose([
    transforms.ToTensor(),
    transforms.Grayscale(),
    transforms.Resize((50, 50))
])

transform2 = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((50, 50))
])



image = Image.open('data/grayscale.jpeg')
image = model(transform1(image).to(device = device)).to(device = device).unsqueeze(0)

transform3 = transforms.Compose([transforms.ToPILImage(), transforms.Resize(int(image.shape[0]), int(image.shape[1].item()))])
transform3(image).save('colorized.jpg')
# Proper transform: convert to tensor and normalize (SVHN stats)

#optimizer = optim.Adam(model.parameters(), lr = 1e-3)
#criterion = nn.MSELoss()

#batch_no = 1

#for e in range(29):
    #for b in range(0, 10000, 100):
        #print('epoch', e + 1, 'batch no', batch_no, end = '\r')
        #batch = ds[b:b + 100]
        
        #pytorch_tensor_input_image = torch.stack([transform1(image) for image in batch['image']]).to(device)
        #pytorch_tensor_output_image = torch.stack([transform2(image) for image in batch['image']]).to(device)
         
        #y_pred = model(pytorch_tensor_input_image)
        #loss = criterion(y_pred, pytorch_tensor_output_image)

        #optimizer.zero_grad()
        #loss.backward()
        #optimizer.step()

        #batch_no += 1

    #batch_no = 1

#torch.save(model.state_dict(), 'colorizer_weights.pth')



