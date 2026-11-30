import pandas as pd
import torch
import os


split_csv_path = 'C:/Users/Asus/Desktop/mahdiar/dataset/twibot 20 main/Twibot-20/split.csv'

processed_dir = 'C:/Users/Asus/Desktop/mahdiar/article code/BotDGT-master/data/Twibot-20/processed/'


os.makedirs(processed_dir, exist_ok=True)


try:
    df_split = pd.read_csv(split_csv_path)
except FileNotFoundError:
    print(f"Error: The file {split_csv_path} was not found.")
    exit()


train_indices = df_split[df_split['split'] == 'train'].index.tolist()
val_indices = df_split[df_split['split'] == 'val'].index.tolist()
test_indices = df_split[df_split['split'] == 'test'].index.tolist()


train_idx_tensor = torch.tensor(train_indices, dtype=torch.long)
val_idx_tensor = torch.tensor(val_indices, dtype=torch.long)
test_idx_tensor = torch.tensor(test_indices, dtype=torch.long)


torch.save(train_idx_tensor, os.path.join(processed_dir, 'train_idx.pt'))
torch.save(val_idx_tensor, os.path.join(processed_dir, 'val_idx.pt'))
torch.save(test_idx_tensor, os.path.join(processed_dir, 'test_idx.pt'))

print(f"Successfully created and saved:")
print(f"- {os.path.join(processed_dir, 'train_idx.pt')} with {len(train_indices)} indices")
print(f"- {os.path.join(processed_dir, 'val_idx.pt')} with {len(val_indices)} indices")
print(f"- {os.path.join(processed_dir, 'test_idx.pt')} with {len(test_indices)} indices")
