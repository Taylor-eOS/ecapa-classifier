import os
import time
import glob
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchcrf import CRF
from utils import AudioDataset, extract_embedding_batch
from settings import CONTEXT_WINDOW, NHEAD, NUM_ENCODER_LAYERS, DIM_FEEDFORWARD, DROPOUT, BATCH_SIZE, LEARNING_RATE, MIN_ACCURACY, ACCURACY_THRESHOLD, EARLY_STOPPING, BATCHES_PER_EPOCH, MAX_EPOCHS, NUM_CLASSES, EMBEDDING_DIM, CLASSES

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class AudioClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_proj = nn.Linear(EMBEDDING_DIM, DIM_FEEDFORWARD)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=DIM_FEEDFORWARD,
            nhead=NHEAD,
            dim_feedforward=DIM_FEEDFORWARD * 2,
            dropout=DROPOUT,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=NUM_ENCODER_LAYERS)
        self.fc = nn.Linear(DIM_FEEDFORWARD, NUM_CLASSES)
        self.crf = CRF(NUM_CLASSES, batch_first=True)

    def forward(self, x, labels=None, mask=None):
        x = self.input_proj(x)
        x = self.transformer(x, src_key_padding_mask=mask)
        emissions = self.fc(x)
        if labels is not None:
            loss = -self.crf(emissions, labels, mask=mask, reduction='mean')
            return loss
        preds = self.crf.decode(emissions, mask=mask)
        return emissions, preds

def get_filename(epoch):
    epoch = str(epoch)
    return f'ecapa_transformer_{CONTEXT_WINDOW}_{DIM_FEEDFORWARD}_{epoch}.pth'

def get_matching_file(filename_func):
    matching_files = glob.glob(filename_func('*'))
    if not matching_files:
        raise ValueError("No matching model file found for the current architecture parameters.")
    matching_files.sort(key=os.path.getmtime, reverse=True)
    return matching_files[0]

def get_model(filename=None):
    model = AudioClassifier().to(DEVICE)
    if filename:
        checkpoint = torch.load(filename, map_location=DEVICE, weights_only=True)
        model.load_state_dict(checkpoint)
        print(f'Loaded model from {filename}')
    return model

def evaluate(model, val_loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for data, labels in val_loader:
            data = data.to(DEVICE)
            labels = labels.to(DEVICE)
            seq_labels = labels.unsqueeze(1).expand(-1, CONTEXT_WINDOW)
            loss = model(data, labels=seq_labels)
            total_loss += loss.item()
            emissions, preds = model(data)
            center = CONTEXT_WINDOW // 2
            center_preds = torch.tensor([p[center] for p in preds], device=DEVICE)
            correct += (center_preds == labels).sum().item()
            total += labels.size(0)
    if total == 0:
        print('Validation set empty or too small to evaluate.')
        return float('inf'), 0.0
    avg_loss = total_loss / max(len(val_loader), 1)
    accuracy = correct / total
    return avg_loss, accuracy

def infer(model, file_paths, context_chunks=None):
    model.eval()
    if context_chunks is None:
        context_chunks = file_paths
    embeddings = extract_embedding_batch(context_chunks, DEVICE)
    embeddings = embeddings.unsqueeze(0)
    with torch.no_grad():
        emissions, preds = model(embeddings)
    center = len(context_chunks) // 2
    pred_idx = preds[0][center]
    pred_class = CLASSES[pred_idx]
    prob = torch.softmax(emissions[0, center], dim=0)
    return pred_class, prob

def infer_sequence(model, file_paths):
    model.eval()
    half = CONTEXT_WINDOW // 2
    all_embeddings = extract_embedding_batch(file_paths, DEVICE)
    predictions = []
    probabilities = []
    for i in range(len(file_paths)):
        indices = [max(0, min(i + offset - half, len(file_paths) - 1))
                   for offset in range(CONTEXT_WINDOW)]
        window = all_embeddings[indices].unsqueeze(0)
        with torch.no_grad():
            emissions, preds = model(window)
        center_pred = preds[0][half]
        center_prob = torch.softmax(emissions[0, half], dim=0)
        predictions.append(CLASSES[center_pred])
        probabilities.append(center_prob)
    return predictions, probabilities

def train(model, train_dataset, optimizer, batch_size=BATCH_SIZE, batches_per_epoch=BATCHES_PER_EPOCH):
    total_samples = len(train_dataset)
    if batches_per_epoch is None or batches_per_epoch * batch_size > total_samples:
        subset_indices = list(range(total_samples))
    else:
        num_samples = batches_per_epoch * batch_size
        subset_indices = random.sample(range(total_samples), num_samples)
    subset = Subset(train_dataset, subset_indices)
    loader = DataLoader(subset, batch_size, shuffle=True, drop_last=True)
    model.train()
    total_loss = 0.0
    for data, labels in loader:
        data = data.to(DEVICE)
        labels = labels.to(DEVICE)
        seq_labels = labels.unsqueeze(1).expand(-1, CONTEXT_WINDOW)
        optimizer.zero_grad()
        loss = model(data, labels=seq_labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    avg_loss = total_loss / len(loader)
    print(f'Training Loss: {avg_loss:.3f}')

def main(mode, input_file=None):
    if mode == 'train':
        model = AudioClassifier().to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
        train_dataset = AudioDataset('train', context_window=CONTEXT_WINDOW, device=DEVICE)
        val_dataset = AudioDataset('val', context_window=CONTEXT_WINDOW, device=DEVICE)
        val_loader = DataLoader(val_dataset, BATCH_SIZE, shuffle=False, drop_last=False)
        train_eval_size = min(len(train_dataset), len(val_dataset) * 2)
        train_eval_indices = random.sample(range(len(train_dataset)), train_eval_size)
        train_eval_subset = Subset(train_dataset, train_eval_indices)
        train_eval_loader = DataLoader(train_eval_subset, BATCH_SIZE, shuffle=False, drop_last=False)
        total_batches = len(train_dataset) / BATCH_SIZE
        print(f'Samples: {len(train_dataset)}, Batches: {total_batches:.1f}')
        print(f'Context window: {CONTEXT_WINDOW}')
        print(f'Feedforward dim: {DIM_FEEDFORWARD}')
        print(f'Learning rate: {LEARNING_RATE}')
        print('-Training:-')
        last_val_loss = float('inf')
        highest_accuracy = MIN_ACCURACY
        best_model = None
        for epoch in range(MAX_EPOCHS):
            print(f'Epoch {epoch+1}/{MAX_EPOCHS}')
            start_time = time.time()
            train(model, train_dataset, optimizer)
            elapsed = time.time() - start_time
            print(f'Epoch took {elapsed:.0f}s')
            train_loss, train_accuracy = evaluate(model, train_eval_loader, criterion=None)
            val_loss, val_accuracy = evaluate(model, val_loader, criterion=None)
            loss_gap = val_loss - train_loss
            acc_gap = train_accuracy - val_accuracy
            print(f'Train loss: {train_loss:.3f}  Val loss: {val_loss:.3f}  Gap: {loss_gap:+.3f}')
            print(f'Train acc:  {train_accuracy * 100:.2f}%  Val acc:  {val_accuracy * 100:.2f}%  Gap: {acc_gap * 100:+.2f}%')
            print(f'Val loss delta: {(val_loss - last_val_loss) * -100:.2f}%')
            last_val_loss = val_loss
            filename = get_filename(epoch + 1)
            if val_accuracy >= MIN_ACCURACY and val_accuracy >= highest_accuracy:
                torch.save(model.state_dict(), filename)
                print(f'Model saved as {os.path.basename(filename)}')
                highest_accuracy = val_accuracy
                if best_model and os.path.exists(best_model):
                    os.remove(best_model)
                best_model = filename
            else:
                print('Not saving model due to low accuracy')
            if EARLY_STOPPING and val_accuracy >= ACCURACY_THRESHOLD:
                print(f'Accuracy {val_accuracy:.4f} above threshold. Stopping early.')
                break
            print('')
    elif mode == 'infer':
        if input_file is None:
            raise ValueError("File path required for inference mode.")
        model = get_model(get_matching_file(get_filename))
        pred_class, prob = infer(model, [input_file])
        prob_B = prob[1].item()
        print(f'Prediction: {pred_class} with B probability {prob_B:.2f}')
        return pred_class, prob_B

if __name__ == '__main__':
    import sys
    mode = 'infer' if len(sys.argv) > 1 else 'train'
    input_file = sys.argv[1] if len(sys.argv) > 1 else None
    main(mode, input_file=input_file)

