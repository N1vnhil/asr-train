import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from dataset.librispeech import LibriSpeechDataset
from models.cnn import CNN_ASR
from utils import TextTransform, greedy_decoder
import torchaudio.transforms as T
from tqdm import tqdm
import wandb
import jiwer
import json

EPOCHS = 10

# Initialize wandb
wandb.init(project="asr-cnn-ctc", config={
    "learning_rate": 1e-3,
    "input_dim": 128,
    "num_epochs": EPOCHS,
    "batch_size": 1
})

# Check device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

train_dataset, test_dataset = LibriSpeechDataset(split='train'), LibriSpeechDataset(split='test')
text_transform = TextTransform()

# 1. Use Log-Mel Spectrogram instead of MFCC
audio_transforms = nn.Sequential(
    T.MelSpectrogram(sample_rate=16000, n_mels=128),
    T.AmplitudeToDB(stype='power', top_db=80)
)

# 2. SpecAugment for training
spec_augment = nn.Sequential(
    T.FrequencyMasking(freq_mask_param=30),
    T.TimeMasking(time_mask_param=100)
)

def process_dataset(dataset):
    processed = []
    print(f"Processing {len(dataset)} samples...")
    for i in tqdm(range(len(dataset)), desc="Processing"):
        waveform, _, text = dataset[i]
        # (1, time) -> (1, n_mels, frames)
        features = audio_transforms(waveform)
        
        # 3. Feature Normalization (Crucial for convergence)
        features = (features - features.mean()) / (features.std() + 1e-5)
        
        # 转换为小写并转为数字索引
        label = torch.tensor(text_transform.text_to_int(text.lower()))
        processed.append((features, label))
    return processed

print("Extracting features for train set...")
train_data = process_dataset(train_dataset)
print("Extracting features for test set...")
test_data = process_dataset(test_dataset)

# Model Initialization
# n_class = 29 (28 chars + 1 blank)
model = CNN_ASR(n_feats=128, n_class=29).to(device)

# Optimizer & Loss
optimizer = optim.AdamW(model.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, 
                                          steps_per_epoch=len(train_data), 
                                          epochs=EPOCHS)
criterion = nn.CTCLoss(blank=28).to(device)

# Training Loop
print("Starting training...")
eval_interval = 1000
global_step = 0
best_wer = float('inf')

def evaluate(model, test_data, step):
    model.eval()
    total_wer = 0
    print(f"\nEvaluating at step {step}...")
    
    results_list = []

    with torch.no_grad():
        for features, targets in tqdm(test_data, desc="Evaluating", leave=False):
            features = features.to(device) # (1, n_mfcc, time)
            targets = targets.to(device)
            
            # Forward
            outputs = model(features) # (time, batch, n_class)
            outputs = outputs.transpose(0, 1) # (batch, time, n_class) for decoder
            
            target_lengths = torch.tensor([len(targets)], dtype=torch.long)
            
            decoded_preds, decoded_targets = greedy_decoder(outputs, targets.unsqueeze(0), target_lengths, text_transform)
            
            # Simple WER calculation
            wer = jiwer.wer(decoded_targets[0], decoded_preds[0])
            total_wer += wer
            
            results_list.append({
                "target": decoded_targets[0],
                "prediction": decoded_preds[0],
                "wer": wer
            })
            
            # Print first sample for sanity check
            if total_wer == wer: # First iteration
                print(f"Pred: {decoded_preds[0]}")
                print(f"True: {decoded_targets[0]}")
    
    avg_wer = total_wer / len(test_data) if len(test_data) > 0 else 0
    print(f"Step {step}, Test WER: {avg_wer:.4f}")

    # Save results to JSON
    json_filename = f"output/results_step_{step}.json"
    with open(json_filename, "w", encoding="utf-8") as f:
        json.dump(results_list, f, indent=4, ensure_ascii=False)

    wandb.log({"test_wer": avg_wer, "step": step})
    wandb.save(json_filename) # Upload JSON to wandb
    model.train()
    return avg_wer

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    
    progress_bar = tqdm(train_data, desc=f"Epoch {epoch+1}/{EPOCHS}")
    for features, targets in progress_bar:
        features = features.to(device) # (1, n_mels, time)
        targets = targets.to(device)
        
        # Apply SpecAugment during training
        if model.training:
            features = spec_augment(features)

        # CNN 第一层 stride=2，所以时间维度减半
        input_lengths = torch.full(size=(1,), fill_value=features.size(2) // 2, dtype=torch.long)
        target_lengths = torch.tensor([len(targets)], dtype=torch.long)
        
        optimizer.zero_grad()
        
        # Forward pass
        # output: (time, batch, n_class)
        outputs = model(features) 
        outputs = outputs.log_softmax(2)

        loss = criterion(outputs, targets, input_lengths, target_lengths)
        
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        global_step += 1
        total_loss += loss.item()
        progress_bar.set_postfix(loss=loss.item())
        wandb.log({"batch_loss": loss.item(), "step": global_step})
        
        if global_step % eval_interval == 0:
            avg_wer = evaluate(model, test_data, global_step)
            if avg_wer < best_wer:
                best_wer = avg_wer
                torch.save(model.state_dict(), "cnn_asr_model_best.pth")
                print(f"New best model saved with WER: {best_wer:.4f}")
        
    avg_loss = total_loss / len(train_data)
    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.4f}")
    wandb.log({"epoch_loss": avg_loss, "epoch": epoch+1})

# torch.save(model.state_dict(), "cnn_asr_model_final.pth")
# print("Final model saved.")

