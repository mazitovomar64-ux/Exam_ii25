from fastapi import FastAPI, HTTPException, File, UploadFile
import uvicorn
import io
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader



class ImageWoof(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),


        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2)
    )

    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(128 * 8 * 8, 256),
        nn.ReLU(),
        nn.Linear(256, 10)
    )
  def forward(self, x):
    x = self.first(x)
    x = self.second(x)
    return x



classes = [
    'Australian_terrier',
    'Border_terrier',
    'English_foxhound',
    'Old_English_sheepdog',
    'Rhodesian_ridgeback',
    'Samoyed',
    'Shih-Tzu',
    'beagle',
    'dingo',
    'golden_retriever'
]


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = ImageWoof().to(device)
model.load_state_dict(torch.load('image_model.pth', map_location=device))
model.eval()
image_app = FastAPI()




transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((128, 128))
])



@image_app.post('/predict')
async def image_model(file: UploadFile = File(...)):
    try:
        image_data = await file.read()
        if not image_data:
            raise HTTPException(status_code=404, detail='Файл путой')

        img = Image.open(io.BytesIO(image_data)).convert('RGB')
        image_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(image_tensor)
            pred = y_pred.argmax(dim=1).item()

        return {
            'class_id': pred,
            'class_name': classes[pred]
        }

    except HTTPException as e:
        raise {'Error': str(e)}


if __name__ == '__main__':
    uvicorn.run(image_app, host='127.0.0.1', port=8000)



