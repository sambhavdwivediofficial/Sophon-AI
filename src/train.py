import os
import json
import time
import torch
import numpy as np
import torch.nn.functional as F
from src.model import Sophon
from src.config import SophonConfig
from src.utils import DataLoader
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

# -------------------------------------------------------------------------
# 1. SETUP & GPU CHECK
# -------------------------------------------------------------------------
config = SophonConfig()
config.block_size = 512      # IMPORTANT: Long context learning
torch.manual_seed(1337)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print("------------------------------------------------------")
print(f"--- Hardware Check: Running on {device.upper()}")
if device == 'cuda':
    print(f"    GPU Model: {torch.cuda.get_device_name(0)}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
print("------------------------------------------------------")

# -------------------------------------------------------------------------
# 2. DATASET PATH AUTO-FIX (WORKS ON WINDOWS, COLAB, LINUX)
# -------------------------------------------------------------------------
# Data folder = project_root/data
this_file_dir = os.path.dirname(os.path.abspath(__file__))   # /AI/sophon/
project_root = os.path.abspath(os.path.join(this_file_dir, ".."))   # /AI/
data_path = os.path.join(project_root, "data")               # /AI/data

print(f"Loading JSONL Dataset from '{data_path}'...\n")

if not os.path.exists(data_path):
    raise FileNotFoundError(f"DATA FOLDER NOT FOUND: {data_path}")

enc = DataLoader.get_tokenizer()
token_list = []

for file in os.listdir(data_path):
    if not file.endswith(".jsonl"):
        continue

    print(f"   - Loaded: {file}")
    path = os.path.join(data_path, file)

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except:
                continue

            if "input" not in obj or "output" not in obj:
                continue

            text = f"<user> {obj['input']} </user> <assistant> {obj['output']} </assistant>\n"

            ids = enc.encode(text, allowed_special={'<|endoftext|>'})
            token_list.extend(ids)

# Convert to tensor
train_data = torch.tensor(token_list, dtype=torch.long)
print(f"\nTotal Tokens Prepared: {len(train_data)}")

if len(train_data) < 1000:
    print("CRITICAL ERROR: Too little training data!")
    exit()

# -------------------------------------------------------------------------
# 3. MODEL INITIALIZATION
# -------------------------------------------------------------------------
model = Sophon(config)
total_params = sum(p.numel() for p in model.parameters())/1e6
print(f"\nModel Size: {total_params:.2f}M parameters")

model_path = os.path.join(project_root, "sophon_train.pth")

if os.path.exists(model_path):
    try:
        print(f"Loading existing weights from {model_path}...")
        state = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        print("Resume successful.")
    except Exception as e:
        print("Error loading model:", e)
        print("Starting fresh model...")
else:
    print("Training new model from scratch...")

model.to(device)

# -------------------------------------------------------------------------
# 4. OPTIMIZER & AMP
# -------------------------------------------------------------------------
optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
scaler = torch.cuda.amp.GradScaler()
grad_accum_steps = config.grad_accum_steps

# -------------------------------------------------------------------------
# 5. BATCH FUNCTION
# -------------------------------------------------------------------------
def get_batch():
    ix = torch.randint(len(train_data) - config.block_size, (config.batch_size,))
    x = torch.stack([train_data[i:i+config.block_size] for i in ix])
    y = torch.stack([train_data[i+1:i+config.block_size+1] for i in ix])
    return x.to(device), y.to(device)

# -------------------------------------------------------------------------
# 6. TRAINING LOOP
# -------------------------------------------------------------------------
print(f"\nStarting Training for {config.max_iters} steps...\n")
model.train()

start_time = time.time()
running_loss_sum = 0.0

try:
    for iter in range(1, config.max_iters + 1):

        xb, yb = get_batch()

        with torch.cuda.amp.autocast():
            logits, loss = model(xb, yb)

        loss = loss / grad_accum_steps
        scaler.scale(loss).backward()
        running_loss_sum += loss.item()

        if iter % grad_accum_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        if iter % 100 == 0:
            dt = time.time() - start_time
            true_loss = running_loss_sum * grad_accum_steps
            tps = config.batch_size * config.block_size * 100 / dt
            print(f"Step {iter}/{config.max_iters} | Loss: {true_loss:.4f} | Speed: {tps:.0f} tok/sec")
            running_loss_sum = 0
            start_time = time.time()

        if iter % 500 == 0:
            print(f"Saving checkpoint at step {iter}...")
            torch.save(model.state_dict(), model_path)

except KeyboardInterrupt:
    print("\nTraining manually stopped.")

print("\nTraining Complete.")
torch.save(model.state_dict(), model_path)
print(f"Model saved → {model_path}")