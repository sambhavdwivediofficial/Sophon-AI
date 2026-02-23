# chat.py

import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch, time
from src.model import Sophon
from src.config import SophonConfig
from src.utils import DataLoader

device = 'cuda' if torch.cuda.is_available() else 'cpu'
config = SophonConfig()
config.block_size = 512

print("🧠 Loading Sophon's Brain...")
model = Sophon(config)

state_dict = torch.load("sophon_train.pth", map_location=device, weights_only=True)
model.load_state_dict(state_dict)

model.to(device)
model.eval()

enc = DataLoader.get_tokenizer()
stop_token = enc.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]

def generate(prompt, length=150):
    ids = enc.encode(prompt, allowed_special={"<|endoftext|>"})
    x = torch.tensor(ids).unsqueeze(0).to(device)
    seen = set()

    with torch.no_grad():
        for _ in range(length):
            idx = x[:, -config.block_size:]
            logits, _ = model(idx)
            logits = logits[:, -1, :] / 0.7

            for t in seen:
                logits[0, t] /= 1.25

            probs = torch.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)

            tok = nxt.item()
            seen.add(tok)

            if tok == stop_token:
                break

            x = torch.cat([x, nxt], dim=1)

    return enc.decode(x[0].tolist())

history = ""
print("\nSophon Ready!\n")

while True:
    msg = input("You: ")
    if msg.lower() in ["exit", "quit"]:
        break

    prompt = history + f"<user> {msg} </user><assistant>"
    res = generate(prompt)

    if "<assistant>" in res:
        out = res.split("<assistant>")[-1].strip()
    else:
        out = res.strip()

    print("Sophon:", out, "\n")

    history += f"<user> {msg} </user><assistant> {out} </assistant>"
