from llava.train.train import train

import torch
import datetime
import os
import time
import random
import numpy as np

def init_distributed_mode():
    master_addr = os.getenv('MASTER_ADDR', 'localhost')
    master_port = os.getenv('MASTER_PORT', '29500')
    world_size = int(os.getenv('WORLD_SIZE', 1))
    rank = int(os.getenv('RANK', 0))

    print(f"MASTER_ADDR: {master_addr}")
    print(f"MASTER_PORT: {master_port}")
    print(f"WORLD_SIZE: {world_size}")
    print(f"RANK: {rank}")

    torch.distributed.init_process_group(
        backend='nccl',  # or 'gloo', 'mpi', etc.
        init_method=f'tcp://{master_addr}:{master_port}',
        world_size=world_size,
        rank=rank,
        timeout=datetime.timedelta(seconds=18000)  # Increase timeout if necessary
    )



def set_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.enabled = True

if __name__ == "__main__":

    # NUM_MACHINES = int(os.getenv('NUM_MACHINES', '1'))
    # if NUM_MACHINES > 1:
    # if not torch.distributed.is_initialized():
    #     init_distributed_mode()
    set_seed(42)  # 例子中的种子


    train()
