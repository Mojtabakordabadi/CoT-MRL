
# cotmrl/rewards.py

import os
import re
import json
from collections import Counter
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from memory import CoTAwareMemory


# =========================================================
# 1. Extraction Functions
# =========================================================

def extract_think(text: str) -> str:
    m = re.search(r'<think>(.*?)</think>',text, re.DOTALL)
    return m.group(1).strip() if m else ""

def extract_answer(text: str) -> str:
    m = re.search(r'<answer>(.*?)</answer>',text,re.DOTALL)
    return m.group(1).strip() if m else ""

def extract_boxed(text: str) -> str:
    m = re.search(r'\\boxed\{([^}]*)\}',text)
    return m.group(1).strip() if m else ""


# =========================================================
# 2. Base Reward Functions
# =========================================================
def correctness_reward(prompts,completions,answer, **kwargs):
    responses = [c[0]['content'] for c in completions]
    extracted = [extract_answer(r) or extract_boxed(r)for r in responses]
    return [1.0 if e == a else 0.0 for e, a in zip(extracted, answer)]

def format_reward(completions,**kwargs):
    pattern = (r'<think>.*?</think>\s*'r'<answer>.*?</answer>')
    responses = [c[0]['content'] for c in completions]
    return [0.5 if re.search(pattern, r, re.DOTALL) else 0.0 for r in responses ]

def length_penalty_reward(completions, **kwargs):
    responses = [c[0]['content'] for c in completions ]
    rewards = []
    for r in responses:
        length = len(r.split())
        if 30 <= length <= 300:
            rewards.append(0.2)
        elif length < 10 or length > 500:
            rewards.append(-0.3)
        else:
            rewards.append(0.1)
    return rewards
def self_consistency_reward(prompts,completions, answer,**kwargs):
    responses = [c[0]['content'] for c in completions]
    extracted = [extract_answer(r) or extract_boxed(r)for r in responses ]
    if not extracted:
        return [0.0] * len(completions)
    counts = Counter(e for e in extracted if e )
    if not counts:
        return [0.0] * len(completions)
    majority_ans, majority_count = (counts.most_common(1)[0])
    ratio = majority_count / len(extracted)
    return [0.3 * ratio if e == majority_ans else 0.0 for e in extracted]
# =========================================================
# 3. MetaWeightLearner
# =========================================================

class MetaWeightLearner(nn.Module):
    def __init__(self, meta_update_interval: int = 20,lr: float = 1e-3, log_every: int = 100,log_file: str = "meta_weight_log.jsonl",):
        super().__init__()
        self.raw_weights = nn.Parameter(torch.zeros(4))
        self.optimizer = torch.optim.Adam([self.raw_weights],lr=lr, eps=1e-8)
        self.meta_update_interval = ( meta_update_interval)
        self.buffer = []
        self.step = 0
        self.log_every = log_every
        self.log_file = log_file
        self.loss_history = []
    @property
    def weights(self) -> torch.Tensor:
        return F.softmax(self.raw_weights, dim=0)
    
    def compute_r_adapt(self,bc: float, bs: float, be: float,  nov: float ) -> float:
        with torch.no_grad():
            w = self.weights
            components = torch.tensor([bc, bs, 1 - be, nov], dtype=torch.float32)
            return float(torch.dot(w, components).item())
        
    def collect(self,bc: float,bs: float,be: float,nov: float, is_correct: bool):
        self.buffer.append(([bc, bs, 1 - be, nov],float(is_correct)))
        self.step += 1
        if (self.step % self.meta_update_interval == 0 ):
            self._meta_update_ranking()
        if self.step % self.log_every == 0:
            self._log_weights()

    def _meta_update_ranking(self):
        if len(self.buffer) < 4:
            return

        features = torch.tensor([b[0] for b in self.buffer], dtype=torch.float32).detach()
        labels = torch.tensor( [b[1] for b in self.buffer], dtype=torch.float32).detach()
        pos_mask = labels == 1.0
        neg_mask = labels == 0.0
        if (pos_mask.sum() == 0 or neg_mask.sum() == 0 ):
            self.buffer.clear()
            return
        pos_feats = features[pos_mask]
        neg_feats = features[neg_mask]

        n_pairs = min(50, pos_feats.size(0) * neg_feats.size(0) )
        pos_idx = torch.randint(0,pos_feats.size(0),(n_pairs,))
        neg_idx = torch.randint(0,neg_feats.size(0),(n_pairs,))
        self.optimizer.zero_grad()
        w = self.weights
        score_pos = pos_feats[pos_idx] @ w
        score_neg = neg_feats[neg_idx] @ w
        target = torch.ones(n_pairs)
        loss = F.margin_ranking_loss(
            score_pos,
            score_neg,
            target,
            margin=0.1
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_( [self.raw_weights],max_norm=1.0 )
        self.optimizer.step()
        self.loss_history.append(float(loss.item()))
        self.buffer.clear()

    def _log_weights(self):
        w = self.weights.detach().cpu().tolist()
        recent_losses = (
            self.loss_history[-10:]
            if self.loss_history
            else []
        )
        mean_loss = (float(np.mean(recent_losses)) if recent_losses   else None )
        loss_str = (f"  meta_loss(last10)={mean_loss:.4f}"  if mean_loss   else "")
        print(f"[MetaWeight step={self.step}] "
            f"bc={w[0]:.3f}  "
            f"bs={w[1]:.3f}  "
            f"be={w[2]:.3f}  "
            f"nov={w[3]:.3f}"
            f"{loss_str}"
        )
        record = {
            "step": self.step,
            "bc": round(w[0], 6),
            "bs": round(w[1], 6),
            "be": round(w[2], 6),
            "nov": round(w[3], 6),
            "meta_loss_mean10": (
                round(mean_loss, 6)
                if mean_loss
                else None
            ),
            "raw_weights": [
                round(x, 6)
                for x in
                self.raw_weights.detach().cpu().tolist()
            ],
        }
        with open(self.log_file, "a") as f:
            f.write(
                json.dumps(record) + "\n"
            )
    # -----------------------------------------------------
    # Save Checkpoint 
    # -----------------------------------------------------
    def save_checkpoint(self, path: str):
        os.makedirs( os.path.dirname(os.path.abspath(path)),exist_ok=True )
        state = {"raw_weights": (
                self.raw_weights.detach().cpu()
            ),
            "optimizer_state": self.optimizer.state_dict(),
            "buffer": self.buffer,
            "step": self.step,
            "loss_history": self.loss_history,
            "meta_update_interval": (
                self.meta_update_interval
            ),
            "log_every": self.log_every,
        }

        torch.save(state, path)
    def load_checkpoint(self, path: str):
        state = torch.load(
            path,
            map_location="cpu",
            weights_only=False
        )
        with torch.no_grad():
            self.raw_weights.copy_(
                state["raw_weights"]
            )
        self.optimizer.load_state_dict(state["optimizer_state"])
        self.buffer = state["buffer"]
        self.step = state["step"]
        self.loss_history = (state["loss_history"])
        self.meta_update_interval = (state["meta_update_interval"])
        self.log_every = state["log_every"]
# =========================================================
# 4. AdaptiveMemoryReward
# =========================================================
class AdaptiveMemoryReward:
    def __init__(self,memory: CoTAwareMemory,meta_learner: MetaWeightLearner,lambda2: float = 0.3):
        self.__name__ = "adaptive_memory_reward"
        self.memory = memory
        self.meta_learner = meta_learner
        self.lambda2 = lambda2
    def __call__(
        self,
        prompts,
        completions,
        answer,
        **kwargs
    ):
        responses = [c[0]['content']   for c in completions ]
        questions = [p[-1]['content']  for p in prompts ]
        rewards = []
        for q, r, a in zip(questions,responses,answer):
            cot = extract_think(r)
            pred = (extract_answer(r)or extract_boxed(r))
            is_correct = ( pred == a)
            if not self.memory.is_warmed_up:
                self.memory.insert(q, cot, pred, is_correct)
                rewards.append(0.0)
                continue
            comps = (self.memory.compute_reward_components(q, cot))
            if not comps["valid"]:
                self.memory.insert(q, cot, pred, is_correct)
                rewards.append(0.0)
                continue
            bc = comps["bc"]
            bs = comps["bs"]
            be = comps["be"]
            nov = comps["nov"]

            r_adapt = (self.meta_learner.compute_r_adapt(bc, bs, be, nov))
            self.meta_learner.collect(bc, bs, be, nov, is_correct )
            self.memory.insert(q, cot, pred, is_correct )
            rewards.append(self.lambda2 * r_adapt)
        return rewards
