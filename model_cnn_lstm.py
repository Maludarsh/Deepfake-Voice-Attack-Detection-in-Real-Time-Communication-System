import torch
import torch.nn as nn

class CNNLSTM(nn.Module):
    def __init__(self, input_size=125, num_classes=2):
        super().__init__()
        # Architecture inferred from state_dict keys and errors
        self.conv1 = nn.Conv1d(input_size, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()
        # Bidirectional LSTM, as per your error messages, with hidden_size=128
        self.lstm = nn.LSTM(64, 128, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(256, num_classes)  # 128*2 for bidirectional

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        x = x.permute(0, 2, 1)                  # (batch, input_size, seq_len)
        x = self.relu(self.bn1(self.conv1(x)))  # (batch, 64, seq_len)
        x = self.relu(self.bn2(self.conv2(x)))  # (batch, 64, seq_len)
        x = x.permute(0, 2, 1)                  # (batch, seq_len, 64)
        output, (h, _) = self.lstm(x)           # h: (num_layers*2, batch, hidden)
        h = torch.cat([h[0], h[1]], dim=1)      # (batch, 256), for bidirectional
        out = self.fc(h)                        # (batch, num_classes)
        return out

def build_model(input_size=125, num_classes=2):
    return CNNLSTM(input_size=input_size, num_classes=num_classes)