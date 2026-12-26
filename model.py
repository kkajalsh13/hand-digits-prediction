import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader,TensorDataset
import joblib

class DigitCNN(nn.Module):
    def __init__(self):
        super(DigitCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 64), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def train_model():
    torch.manual_seed(42)

    df = pd.read_csv('data/digits.csv')
    x = df.drop('label', axis=1).values.astype(np.float32).reshape(-1, 1, 8, 8) / 16.0
    y = df['label'].values.astype(np.int64)

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    loader = DataLoader(TensorDataset(torch.tensor(x_train), torch.tensor(y_train)), batch_size=32,  shuffle=True)
    model = DigitCNN()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    history = []
    for epoch in range(10):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
       
        print(f'Epoch {epoch+1}, Loss: {loss.item()}')

        model.eval()
        with torch.no_grad():
            test_loss = loss_fn(model(torch.tensor(x_test)), torch.tensor(y_test))
            print(f'Test Loss: {test_loss.item()}')

        accuracy = (model(torch.tensor(x_test)).argmax(dim=1) == torch.tensor(y_test)).float().mean()
        print(f'Test Accuracy: {accuracy.item()}')
        history.append((epoch+1, loss.item(), test_loss.item(), accuracy.item()))

    torch.save(model.state_dict(), 'digit_cnn.pth')
    pd.DataFrame(history, columns=['epoch', 'train_loss', 'test_loss', 'test_accuracy']).to_csv('training_history.csv', index=False)
    np.savez('training_history.npz', epoch=[h[0] for h in history], train_loss=[h[1] for h in history], test_loss=[h[2] for h in history], test_accuracy=[h[3] for h in history])


if __name__ == '__main__':
    train_model()
