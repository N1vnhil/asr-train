import torch
import torch.nn as nn
import torchaudio.transforms as T
from dataset.librispeech import LibriSpeechDataset
from models.cnn import CNN_ASR
from utils import TextTransform, greedy_decoder
from tqdm import tqdm
import jiwer
import json

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data Loading
    print("Loading test dataset...")
    test_dataset = LibriSpeechDataset(split='test')
    validation_dataset = LibriSpeechDataset(split='valid')
    text_transform = TextTransform()

    # Audio Transforms (Same as train.py)
    audio_transforms = nn.Sequential(
        T.MelSpectrogram(sample_rate=16000, n_mels=128),
        T.AmplitudeToDB(stype='power', top_db=80)
    )

    def process_dataset(dataset):
        processed = []
        print(f"Processing {len(dataset)} samples...")
        for i in tqdm(range(len(dataset)), desc="Processing"):
            waveform, _, text = dataset[i]
            # (1, time) -> (1, n_mels, frames)
            features = audio_transforms(waveform)
            
            # Feature Normalization
            features = (features - features.mean()) / (features.std() + 1e-5)
            
            # Convert text to int labels
            label = torch.tensor(text_transform.text_to_int(text.lower()))
            processed.append((features, label))
        return processed

    print("Extracting features for test set...")
    test_data = process_dataset(test_dataset)
    print("Extracting features for validation set...")
    val_data = process_dataset(validation_dataset)

    # Model Initialization
    model = CNN_ASR(n_feats=128, n_class=29).to(device)

    # Load trained model
    model_path = "cnn_asr_model_best.pth"
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded model from {model_path}")
    except FileNotFoundError:
        print(f"Error: Model file '{model_path}' not found. Please train the model first.")
        return

    def evaluate(data, dataset_name, output_file):
        model.eval()
        total_wer = 0
        results_list = []

        print(f"Starting evaluation on {dataset_name}...")
        with torch.no_grad():
            for features, targets in tqdm(data, desc=f"Evaluating {dataset_name}"):
                features = features.to(device) # (1, n_mels, time)
                targets = targets.to(device)
                
                # Forward
                outputs = model(features) # (time, batch, n_class)
                outputs = outputs.transpose(0, 1) # (batch, time, n_class) for decoder
                
                target_lengths = torch.tensor([len(targets)], dtype=torch.long)
                
                decoded_preds, decoded_targets = greedy_decoder(outputs, targets.unsqueeze(0), target_lengths, text_transform)
                
                # WER calculation
                wer = jiwer.wer(decoded_targets[0], decoded_preds[0])
                total_wer += wer
                
                results_list.append({
                    "target": decoded_targets[0],
                    "prediction": decoded_preds[0],
                    "wer": wer
                })

        avg_wer = total_wer / len(data) if len(data) > 0 else 0
        print(f"{dataset_name} WER: {avg_wer:.4f}")

        # Save results
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results_list, f, indent=4, ensure_ascii=False)
        print(f"Results saved to {output_file}")

    evaluate(test_data, "Test Set", "test_results.json")
    evaluate(val_data, "Validation Set", "validation_results.json")

if __name__ == "__main__":
    main()
