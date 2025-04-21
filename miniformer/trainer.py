from dataclasses import dataclass
import csv
import os
import time
from contextlib import nullcontext
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import trange
from typing import Optional


@dataclass
class TrainConfig:
    steps: int = 800
    lr: float = 3e-3
    log_csv: Optional[str] = None
    use_amp: bool = False
    amp_dtype: Optional[torch.dtype] = None


class Trainer:
    def __init__(self, model, get_batch_fn, vocab_size: int, device, cfg: TrainConfig):
        self.model = model
        self.get_batch = get_batch_fn
        self.vocab_size = vocab_size
        self.device = device
        self.cfg = cfg
        self.opt = optim.AdamW(model.parameters(), lr=cfg.lr)
        self.loss_fn = nn.CrossEntropyLoss()
        self._csv_writer = None
        self._csv_file = None
        self.scaler = None
        if cfg.log_csv:
            Path(os.path.dirname(cfg.log_csv) or '.').mkdir(parents=True, exist_ok=True)
            self._csv_file = open(cfg.log_csv, 'w', newline='')
            self._csv_writer = csv.writer(self._csv_file)
            self._csv_writer.writerow(['step', 'loss', 'tokens_per_s'])
        if cfg.use_amp and device.type == 'cuda':
            self.scaler = torch.cuda.amp.GradScaler()

    def __del__(self):
        if self._csv_file:
            try:
                self._csv_file.close()
            except Exception:
                pass

    def train(self, steps=800, tokens_per_step: Optional[int] = None):
        self.model.train()
        loop = trange(1, steps + 1, leave=False)
        t_prev = time.perf_counter()
        for step in loop:
            x, y = self.get_batch()
            amp_ctx = nullcontext()
            if self.cfg.use_amp and self.device.type == 'cuda':
                amp_ctx = torch.cuda.amp.autocast(dtype=self.cfg.amp_dtype)
            with amp_ctx:
                logits = self.model(x)
                loss = self.loss_fn(logits.reshape(-1, self.vocab_size), y.reshape(-1))
            self.opt.zero_grad(set_to_none=True)
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.opt)
                self.scaler.update()
            else:
                loss.backward()
                self.opt.step()

            t_now = time.perf_counter()
            dt = max(1e-9, t_now - t_prev)
            t_prev = t_now
            tps = (tokens_per_step or (x.numel())) / dt
            loop.set_description(f"loss {loss.item():.4f} | tok/s {tps:,.0f}")
            if self._csv_writer:
                self._csv_writer.writerow([step, float(loss.item()), float(tps)])
        return self.model


def train(model, get_batch_fn, vocab_size, device, steps=800, lr=3e-3, log_csv: Optional[str] = None, use_amp: bool = False, amp_dtype: Optional[torch.dtype] = None):
    cfg = TrainConfig(steps=steps, lr=lr, log_csv=log_csv, use_amp=use_amp, amp_dtype=amp_dtype)
    tokens_per_step = None
    try:
        # Expect (B, T)
        bx, by = get_batch_fn()
        tokens_per_step = bx.numel()
    except Exception:
        pass
    return Trainer(model, get_batch_fn, vocab_size, device, cfg).train(steps, tokens_per_step)
