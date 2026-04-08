import os
import torch
import torchaudio
import soundfile as sf
from torch.utils.data import Dataset
from speechbrain.pretrained import EncoderClassifier
from settings import CLASSES, SAMPLING_RATE

_encoder = None

def get_encoder(device):
    global _encoder
    if _encoder is None:
        _encoder = EncoderClassifier.from_hparams(
            source='speechbrain/spkrec-ecapa-voxceleb',
            run_opts={'device': str(device)},
            savedir='pretrained/ecapa'
        )
    return _encoder

def extract_embedding(file_path, device):
    encoder = get_encoder(device)
    signal, fs = sf.read(file_path)
    signal = torch.tensor(signal, dtype=torch.float32)
    if signal.ndim > 1:
        signal = signal.mean(dim=-1, keepdim=False)
    signal = signal.unsqueeze(0)
    if fs != SAMPLING_RATE:
        signal = torchaudio.functional.resample(signal, fs, SAMPLING_RATE)
    signal = signal.to(device)
    with torch.no_grad():
        embedding = encoder.encode_batch(signal)
    return embedding.squeeze()

def extract_embedding_batch(file_paths, device):
    embeddings = [extract_embedding(p, device) for p in file_paths]
    return torch.stack(embeddings)

class AudioDataset(Dataset):
    def __init__(self, data_dir, context_window, device):
        self.context_window = context_window
        self.samples = []
        self.labels = []
        for label, class_name in enumerate(CLASSES):
            class_dir = os.path.join(data_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            for file_name in sorted(os.listdir(class_dir)):
                if file_name.lower().endswith('.wav'):
                    self.samples.append(os.path.join(class_dir, file_name))
                    self.labels.append(label)
        print(f'Pre-computing embeddings for {len(self.samples)} files in {data_dir}...')
        all_embeddings = extract_embedding_batch(self.samples, device)
        self.embeddings = all_embeddings.cpu()
        self.labels = torch.tensor(self.labels, dtype=torch.long)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        half = self.context_window // 2
        n = len(self.samples)
        indices = [max(0, min(idx + offset - half, n - 1)) for offset in range(self.context_window)]
        features = self.embeddings[indices]
        return features, self.labels[idx]

