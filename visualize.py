import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from train import SimpleCNN  # import your model class

# -----------------------------
# Load Model
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleCNN().to(device)
model.load_state_dict(torch.load("mnist_model.pth", map_location=device))
model.eval()

# -----------------------------
# Load Test Data
# -----------------------------
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

# Show 5 sample predictions
for i in range(5):
    img, label = test_dataset[i]
    with torch.no_grad():
        output = model(img.unsqueeze(0).to(device))
        pred = output.argmax(dim=1).item()
    plt.imshow(img.squeeze(), cmap="gray")
    plt.title(f"True: {label}, Pred: {pred}")
    plt.show()
