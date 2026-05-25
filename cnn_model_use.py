import torch.nn as nn
import torch
import torch.optim as optim
from torchvision import transforms
from datasets import load_dataset

class DigitClassifier(nn.Module):
    def __init__(self):
     super().__init__()
     self.classifier = nn.Sequential(
        nn.Conv2d(in_channels = 3, out_channels = 6, kernel_size = 3, padding = 1),
        nn.LeakyReLU(),
        nn.Conv2d(in_channels = 6, out_channels = 12, kernel_size = 3, padding = 1),
        nn.LeakyReLU(),
        nn.Conv2d(in_channels = 12, out_channels = 24, kernel_size = 3, padding = 1),
        nn.LeakyReLU(),
        nn.Conv2d(in_channels = 24, out_channels = 48, kernel_size = 3, padding = 1),
        nn.LeakyReLU(),
        nn.Conv2d(in_channels = 48, out_channels = 96, kernel_size = 3, padding = 1),
        nn.LeakyReLU(),
        nn.Conv2d(in_channels = 96, out_channels = 192, kernel_size = 3, padding = 1),
        nn.LeakyReLU(),
        nn.Conv2d(in_channels = 192, out_channels = 384, kernel_size = 3, padding = 1),
        nn.LeakyReLU(),
        nn.Conv2d(in_channels = 384, out_channels = 230, kernel_size = 3, padding = 1),
        nn.LeakyReLU(),
        nn.Conv2d(in_channels = 230, out_channels = 330, kernel_size = 3, padding = 1),
        nn.LeakyReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(330, 10),
        nn.Softmax()
     )

    def forward(self, x):
     y = self.classifier(x)

     return y
    

ds = load_dataset("svhn", 'cropped_digits')['test']
ds.shuffle(seed = 46)
ds = ds[:100]
print(ds)
model = DigitClassifier().cuda()

model.load_state_dict(torch.load('/home/yash/torchwork/digit_classifier_weights.pth'))

transform = transforms.ToTensor()
prediction = model(torch.stack([transform(image) for image in ds['image']]).cuda())
print(torch.argmax(prediction, dim = -1))
print(torch.tensor(ds['label']).cuda())
testcases_result = (torch.argmax(prediction, dim = -1) == torch.tensor(ds['label']).cuda())
print('correct answers', testcases_result.sum().item())
print('total questions', testcases_result.shape[0])