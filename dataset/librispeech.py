import os
import torchaudio
import pandas as pd
import io
from torch.utils.data import Dataset

class LibriSpeechDataset(Dataset):
    PATHS = {
        'train': '/mnt/new6/data/librispeech_asr/clean/train.100/',
        'test': '/mnt/new6/data/librispeech_asr/clean/test/',
        'valid': '/mnt/new6/data/librispeech_asr/clean/validation/'
    }

    def __init__(self, split='train', root_path=None):
        """
        Args:
            split (str): One of 'train', 'test', 'valid'. Used if root_path is None.
            root_path (str, optional): Path to the dataset directory. Overrides split.
        """
        if root_path:
            self.root_path = root_path
        else:
            self.root_path = self.PATHS.get(split)
            if self.root_path is None:
                raise ValueError(f"Unknown split: {split}. Available splits: {list(self.PATHS.keys())}")
        
        if not os.path.exists(self.root_path):
             print(f"Warning: Path {self.root_path} does not exist.")

        self.data = pd.DataFrame()
        self._load_data()

    def _load_data(self):
        if not os.path.exists(self.root_path):
            return

        parquet_files = [f for f in os.listdir(self.root_path) if f.endswith('.parquet')]
        parquet_files.sort()
        
        dfs = []
        for f in parquet_files:
            path = os.path.join(self.root_path, f)
            try:
                df = pd.read_parquet(path)
                dfs.append(df)
            except Exception as e:
                print(f"Error reading {path}: {e}")
        
        if dfs:
            self.data = pd.concat(dfs, ignore_index=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data.iloc[idx]
        
        # Audio is in bytes inside a dict
        audio_data = item['audio']
        if isinstance(audio_data, dict) and 'bytes' in audio_data:
            audio_bytes = audio_data['bytes']
        else:
            # Handle case where it might be just bytes or different structure
            audio_bytes = audio_data

        waveform, sample_rate = torchaudio.load(io.BytesIO(audio_bytes))
        return waveform, sample_rate, item['text']