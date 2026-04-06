import io
from fastapi import APIRouter, UploadFile, File, HTTPException
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

class CheckCifar(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 2 * 2, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 100),
        )

    def forward(self, x):
        x = self.first(x)
        x = self.second(x)
        return x


transform_data = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

cifar100_router = APIRouter(prefix='/cifar100', tags=['Cifar100'])


device = torch.device('cpu')

model = CheckCifar().to(device)
model.load_state_dict(torch.load("mysite/Dl_models/model_Cifar100 (1).pth", map_location=device))
model.eval()

class_names = ['apple','aquarium_fish','baby','bear','beaver',
 'bed','bee','beetle','bicycle','bottle','bowl','boy','bridge',
 'bus','butterfly','camel','can','castle','caterpillar','cattle',
 'chair','chimpanzee','clock','cloud','cockroach','couch','crab',
 'crocodile','cup','dinosaur','dolphin','elephant','flatfish',
 'forest','fox','girl','hamster','house','kangaroo','keyboard',
 'lamp','lawn_mower','leopard','lion','lizard','lobster','man',
 'maple_tree','motorcycle','mountain','mouse','mushroom','oak_tree',
 'orange','orchid','otter','palm_tree','pear','pickup_truck','pine_tree',
 'plain','plate','poppy','porcupine','possum','rabbit','raccoon','ray',
 'road','rocket','rose','sea','seal','shark','shrew','skunk','skyscraper',
 'snail','snake','spider','squirrel','streetcar','sunflower','sweet_pepper',
 'table','tank','telephone','television','tiger','tractor','train','trout',
 'tulip','turtle','wardrobe','whale','willow_tree','wolf','woman','worm']

@cifar100_router.post('/predict')
async def predict_cifar100(image: UploadFile = File(...)):
    try:
        image_bytes = await image.read()
        if not image_bytes:
            raise HTTPException(status_code=404, detail="No image")

        img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        img_tensor = transform_data(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            pred_index = y_pred.argmax(dim=1).item()
            pred_label = class_names[pred_index]

        return {"Answer": pred_label}

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))




