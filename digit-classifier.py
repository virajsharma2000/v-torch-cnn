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
     )


    def forward(self, x):
     y = self.classifier(x)

     return y




ds = load_dataset("svhn", 'cropped_digits')['train']
ds.shuffle(seed = 46)

digit_classifier = DigitClassifier().cuda()

transform = transforms.ToTensor()

optimizer = optim.Adam(digit_classifier.parameters(), lr = 1e-4)
critition = nn.CrossEntropyLoss(ignore_index = -1)

batch_no = 1

for e in range(29):
 for b in range(0,  10000, 100):
    print('epoch', e + 1, 'batch no', batch_no, end = '\r')
    batch = ds[b:b + 100]

    pytorch_tensor_image = torch.stack([transform(image) for image in batch['image']]).to('cuda:0')

    labels = torch.tensor(batch['label'])
    labels[labels == 10] = 0
    labels = labels.to('cuda:0')

    y_pred = digit_classifier(pytorch_tensor_image)
    loss = critition(y_pred, labels)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    batch_no += 1

 batch_no = 1


torch.save(digit_classifier.state_dict(), 'digit_classifier_weights.pth')
    
   
