# 300M Sophon
from dataclasses import dataclass

@dataclass
class SophonConfig:
    # MODEL SIZE
    block_size: int = 512 
    vocab_size: int = 30000

    n_layer: int = 20    
    n_head: int = 16
    n_embd: int = 1024     

    dropout: float = 0.05     
    bias: bool = True

    # TRAINING
    batch_size: int = 8
    learning_rate: float = 3e-4  
    max_iters: int = 5000   
    eval_interval: int = 200
    device: str = 'cuda'

    # GRADIENT ACCUMULATION
    grad_accum_steps: int = 2
