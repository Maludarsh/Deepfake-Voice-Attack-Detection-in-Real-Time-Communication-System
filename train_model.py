import os
os.makedirs("models", exist_ok=True)
import torch
import torch.optim as optim
from model_cnn_lstm import build_model
from dataset_loader import make_dataset
import numpy as np

# Use n_mfcc=125 throughout
input_size = 125
num_classes = 2
model = build_model(input_size, num_classes)
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = torch.nn.CrossEntropyLoss()

X, y = make_dataset('data/real', 'data/fake', n_mfcc=input_size)
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.long)

epochs = 100
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    logits = model(X)
    loss = criterion(logits, y)
    loss.backward()
    optimizer.step()
    pred = logits.argmax(dim=1)
    acc = (pred == y).float().mean().item()
    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}, Accuracy: {acc:.2f}")
torch.save(model.state_dict(), "models/model_cnn_lstm_best.pth")
print("Model saved to models/model_cnn_lstm_best.pth")