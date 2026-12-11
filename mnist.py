# Modified copy of mnist.py from https://github.com/declare-lab/EFLA (CC-BY-4.0),
# commit f188eae5133bb3aa37c441980db5a440db396f05, by Jingdi Lei, Di Zhang, Soujanya Poria.
# Changed lines are marked "# [patch]"; the full list of changes is in README.md.
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
from tqdm import tqdm
import torch.multiprocessing as mp
import queue
import random
import argparse, json, sys, time  # [patch] CLI + JSON output

UPSTREAM_COMMIT = "f188eae5133bb3aa37c441980db5a440db396f05"  # [patch]


# --- Setting ---
BATCH_SIZE = 128
DIM = 64          
LR = 1e-3
STEPS_TO_LOG = 900 
SEQ_LEN = 784

CHECKPOINT_DIR = "./checkpoints"  # [patch] overridden by --out-dir; no longer created at import time

def seed_everything(seed: int, deterministic: bool = True):
    import os, random
    import numpy as np
    import torch
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

plt.rcParams.update({
    "figure.dpi": 160,         
    "savefig.dpi": 300,        
    "font.size": 16,           
    "axes.titlesize": 18,      
    "axes.labelsize": 16,      
    "legend.fontsize": 12,     
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "grid.alpha": 0.3,
    "axes.grid": True,
    "axes.spines.top": False,  
    "axes.spines.right": False
})

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except Exception:
    pass

def smooth_curve(points, factor=0.85):
    smoothed_points = []
    for point in points:
        if smoothed_points:
            previous = smoothed_points[-1]
            smoothed_points.append(previous * factor + point * (1 - factor))
        else:
            smoothed_points.append(point)
    return smoothed_points

def ckpt_path(method_name, rank, tag="same_lr"):
    fname = f"{method_name.lower()}_gpu{rank}_{tag}.pt"
    return os.path.join(CHECKPOINT_DIR, fname)

def save_checkpoint(method_name, rank, model, optimizer=None, extra=None, tag="final"):
    state = {
        "method": method_name,
        "rank": rank,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "extra": extra or {},
        "torch_version": torch.__version__,
    }
    torch.save(state, ckpt_path(method_name, rank, tag))



class AdditiveGaussianNoise:
    def __init__(self, noise_std=0.02):
        self.noise_std = noise_std

   
    def __call__(self, tensor):
        noise = torch.randn_like(tensor) * self.noise_std
        return tensor + noise



class LinearAttentionClassifier(torch.nn.Module):
    def __init__(self, method='efla', key_norm='default'):  # [patch] key_norm: ablation switch, see README
        super().__init__()
        self.input_proj = torch.nn.Linear(1, DIM, bias=False)
        self.pos_emb = torch.nn.Parameter(torch.randn(SEQ_LEN, DIM) * 0.02)
        self.act = torch.nn.GELU()
        self.method = method
        self.key_norm = key_norm  # [patch] 'default' = upstream behaviour (EFLA raw keys, DeltaNet L2 keys)

    
        self.q_proj = torch.nn.Linear(DIM, DIM, bias=False)
        self.k_proj = torch.nn.Linear(DIM, DIM, bias=False)
        self.v_proj = torch.nn.Linear(DIM, DIM, bias=False)
        self.beta_proj = torch.nn.Linear(DIM, 1)

        self.norm = torch.nn.LayerNorm(DIM)
        self.classifier = torch.nn.Linear(DIM, 10)

       
        torch.nn.init.xavier_uniform_(self.q_proj.weight)
        torch.nn.init.xavier_uniform_(self.k_proj.weight)
        torch.nn.init.xavier_uniform_(self.v_proj.weight)
        torch.nn.init.constant_(self.beta_proj.bias, -2.0)
        

    def forward(self, x):
        x = self.input_proj(x)
        x = x + self.pos_emb
        x = self.act(x)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        beta = torch.sigmoid(self.beta_proj(x))

        S = torch.zeros(x.size(0), DIM, DIM, device=x.device)
        for t in range(x.size(1)):
            q_t, k_t, v_t, beta_t = q[:, t], k[:, t], v[:, t], beta[:, t]
            q_t = F.normalize(q_t, p=2, dim=-1)

            if self.method == 'efla':
                if self.key_norm == 'l2':  # [patch] ablation: EFLA with L2-normalized keys
                    k_t = F.normalize(k_t, p=2, dim=-1)
                # k_t can be scaled freely
                lambda_t = (k_t*k_t).sum(dim=-1,keepdim=True).clamp(min=1e-6)
                tmp_x = beta_t * lambda_t
                alpha_t = -torch.expm1(-tmp_x) / (lambda_t + 1e-6)
                k_usage = k_t
            elif self.method == 'DeltaNet':
                
                k_norm = k_t if self.key_norm == 'raw' else F.normalize(k_t, p=2, dim=-1)  # [patch] ablation: raw keys
                alpha_t = beta_t
                k_usage = k_norm

            alpha_t = alpha_t.view(-1, 1, 1)

            k_S = torch.einsum('bd, bdn -> bn', k_usage, S)
            decay_term = alpha_t * torch.einsum('bd, bn -> bdn', k_usage, k_S)
            input_term = alpha_t * torch.einsum('bd, bn -> bdn', k_usage, v_t)
            S = S - decay_term + input_term

        last_output = torch.einsum('bdn, bd -> bn', S, q[:, -1])
        return self.classifier(self.norm(last_output))

def get_mnist_data(train_ratio=1.0):
    
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(), 
        transforms.Lambda(lambda x: x.view(-1,1)),
    ])
    
    
    train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)  # [patch] download=True
    test_dataset = datasets.MNIST(root='./data', train=False, transform=transform, download=True)  # [patch] download=True

    if train_ratio < 1.0:
        subset_size = int(len(train_dataset) * train_ratio)
        train_dataset, _ = torch.utils.data.random_split(train_dataset, [subset_size, len(train_dataset) - subset_size])


    
    train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    return train_loader, test_loader


def train_phase(model, loader, phase_name, device, log_queue):
    
    log_queue.put(f"[GPU {device[-1]}] {phase_name} Training Started...")
    
    model.train()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    loss_curve = []

    
    total_batches = len(loader)

    for batch_idx, (data, target) in enumerate(loader):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = F.cross_entropy(output, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if batch_idx < STEPS_TO_LOG:
            loss_curve.append(loss.item())
        


        if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == total_batches:
            progress = (batch_idx + 1) / total_batches * 100
            msg = f"[GPU {device[-1]} | {phase_name}] Step {batch_idx+1}/{total_batches} ({progress:.0f}%) | Loss: {loss.item():.4f}"
            log_queue.put(msg)
            
    return loss_curve


def test_phases_all(model, loader, device, log_queue):
    results = {}
    model.eval()
 
    def run_test_loop(name, data_modifier_func, param_list):
        log_queue.put(f"[GPU {device[-1]}] Testing {name}...")
        seed_everything(42)
        accs = []
        with torch.no_grad():
            for param in param_list:
                correct = 0; total = 0
                for data, target in loader:
                    data, target = data.to(device), target.to(device)
                    
                    modified_data = data_modifier_func(data, param)
                    
                    output = model(modified_data)
                    pred = output.argmax(dim=1, keepdim=True)
                    correct += (pred.view(-1)==target.view(-1)).sum().item()
                    total += target.size(0)
                
                acc = 100.0 * correct / total
                accs.append(acc)
                
                log_queue.put(f"  -> [GPU {device[-1]}] {name} (Param={param}): {acc:.2f}%")
        return accs

    # 1. OOD
    results['ood'] = (
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0,10.0],
        run_test_loop("OOD Intensity", lambda d, s: d * s, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0,10.0])
    )

    # 2. Additive Noise
    results['noise'] = (
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        run_test_loop("Additive Noise", lambda d, n: d + torch.randn_like(d)*n, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    )

    # 3. Dropout
    results['dropout'] = (
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        run_test_loop("Dropout", lambda d, p: d * torch.bernoulli(torch.ones_like(d)*(1-p)), [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    )

    return results


# [patch] Everything below replaces upstream's worker_process() and __main__ block (the
# multiprocessing launcher on cuda:1 / cuda:2 and the paired DeltaNet-vs-EFLA PDF plots).
# One process now trains and tests ONE method with ONE seed on cuda:0 and writes a JSON file.
# The call order inside a run is the same as upstream's worker:
#   seed_everything(seed) -> get_mnist_data() -> model init -> train_phase -> test_phases_all -> checkpoint

class StdoutLog:  # [patch]
    """Stands in for upstream's mp.Queue: train_phase / test_phases_all call log_queue.put(msg)."""
    def put(self, msg):
        print(msg, flush=True)


def run_single(method_name, seed, out_dir, rank=0, key_norm='default'):  # [patch]
    global CHECKPOINT_DIR
    CHECKPOINT_DIR = out_dir
    log_queue = StdoutLog()
    device = f'cuda:{rank}'
    started_at = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    default_keys = 'raw' if method_name == 'efla' else 'l2'
    keys = default_keys if key_norm == 'default' else key_norm  # key handling actually used
    suffix = '' if keys == default_keys else f'_{keys}keys'     # only non-default runs get a suffix
    print(f"method={method_name} keys={keys} seed={seed} device={device} ({torch.cuda.get_device_name(device)}) "
          f"torch={torch.__version__} out_dir={out_dir}", flush=True)

    seed_everything(seed)

    train_loader, test_loader = get_mnist_data()

    model = LinearAttentionClassifier(method_name, key_norm=key_norm).to(device)

    t0 = time.time()
    loss_curve = train_phase(model, train_loader, method_name.upper(), device, log_queue)
    torch.cuda.synchronize(device)
    t1 = time.time()
    test_results = test_phases_all(model, test_loader, device, log_queue)
    torch.cuda.synchronize(device)
    t2 = time.time()
    ckpt_tag = f"seed{seed}" if not suffix else f"{keys}keys_seed{seed}"
    save_checkpoint(method_name, rank, model, extra={'seed': seed, 'keys': keys}, tag=ckpt_tag)

    result = {
        'method': method_name,
        'keys': keys,
        'seed': seed,
        'upstream_commit': UPSTREAM_COMMIT,
        'config': {'batch_size': BATCH_SIZE, 'dim': DIM, 'lr': LR, 'seq_len': SEQ_LEN},
        'loss': loss_curve,
        'tests': {name: {'param': list(params), 'acc': list(accs)}
                  for name, (params, accs) in test_results.items()},
        'train_time_s': round(t1 - t0, 2),
        'test_time_s': round(t2 - t1, 2),
        'peak_mem_allocated_mib': round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
        'peak_mem_reserved_mib': round(torch.cuda.max_memory_reserved(device) / 2**20, 1),
        'device_name': torch.cuda.get_device_name(device),
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'argv': sys.argv,
        'started_at': started_at,
        'finished_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    }
    out_path = os.path.join(out_dir, f"{method_name.lower()}{suffix}_seed{seed}.json")
    with open(out_path + '.tmp', 'w') as f:
        json.dump(result, f, indent=1)
    os.replace(out_path + '.tmp', out_path)
    print(f"train {result['train_time_s']:.1f}s | test {result['test_time_s']:.1f}s | "
          f"peak mem alloc {result['peak_mem_allocated_mib']:.0f} MiB, "
          f"reserved {result['peak_mem_reserved_mib']:.0f} MiB", flush=True)
    print(f"Saved {out_path}", flush=True)
    return result


if __name__ == '__main__':  # [patch]
    parser = argparse.ArgumentParser(
        description="EFLA vs DeltaNet on pixel-level sequential MNIST: train + test one method, one seed.")
    parser.add_argument('--method', required=True, choices=['efla', 'DeltaNet'])
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--out-dir', default='runs',
                        help="where the JSON result and the checkpoint go (default: runs)")
    parser.add_argument('--key-norm', default='default', choices=['default', 'l2', 'raw'],
                        help="ablation only: key handling in the recurrence. 'default' = upstream "
                             "(EFLA raw keys, DeltaNet L2-normalized keys)")
    args = parser.parse_args()

    os.makedirs('./data', exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    run_single(args.method, args.seed, args.out_dir, key_norm=args.key_norm)
