
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import json
import math
import pickle
import random
import warnings
from dataclasses import dataclass
from typing import Optional
import numpy as np
import torch
from datasets import load_dataset, Dataset
from transformers import (AutoTokenizer,AutoModelForCausalLM,TrainerCallback,set_seed,)
from transformers.trainer_utils import get_last_checkpoint

from trl import GRPOConfig, GRPOTrainer

from memory import CoTAwareMemory, MemoryConfig
from rewards import (
    MetaWeightLearner,
    AdaptiveMemoryReward,
    correctness_reward,
    format_reward,
    length_penalty_reward,
    self_consistency_reward,)
# *************************************************************************
# Training Configuration
@dataclass
class TrainConfig:
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    dataset_name: str = "gsm8k"
    num_epochs: int = 1
    seed: int = 2025
    batch_size: int = 1
    grad_accum: int = 8
    max_completion: int = 300
    lambda1: float = 1.0
    lambda2: float = 0.3
    lambda3: float = 0.1
    warmup_steps: int = 100
    n_clusters: int = 20
    recluster_interval: int = 50
    use_consistency: bool = True
    output_dir: str = "./outputs"
    save_steps: int = 100
    learning_rate: float = 5e-6
    num_generations: int = 16
    use_vllm: bool = True
    vllm_gpu_memory_utilization: float = 0.35
    bf16: bool = True
    # Memory encoder
    memory_model_name: str = "all-MiniLM-L6-v2"

# Dataset Loaders

SYSTEM_PROMPT = (
    "A conversation between User and Assistant. "
    "The user asks a question, and the Assistant solves it. "
    "The Assistant first thinks about the reasoning process in the mind "
    "and then provides the user with the answer. The reasoning process "
    "and answer are enclosed within <think> </think> and "
    "<answer> </answer> tags respectively."
)
def get_gsm8k_dataset(split: str = "train") -> Dataset:
    data = load_dataset("openai/gsm8k","main")[split]
    def make_prompt(x):
        short = (x["answer"].split("####")[-1].strip()if "####" in x["answer"]else x["answer"])
        return {
            "prompt": [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": x["question"]
                },
            ],
            "answer": short,
        }

    return data.map(make_prompt,remove_columns=data.column_names)


#  Checkpoint Manager


class SaveMemoryCallback(TrainerCallback):
    """
    Saves CoT memory and MetaWeightLearner state
    alongside the standard TRL checkpoint.
    """

    def __init__(self, memory: CoTAwareMemory,meta_learner: MetaWeightLearner ):
        self.memory = memory
        self.meta_learner = meta_learner
    def on_save(self,args,state, control, **kwargs):
        ckpt_dir = os.path.join(args.output_dir,f"checkpoint-{state.global_step}")
        os.makedirs(ckpt_dir, exist_ok=True  )   

        #  Save MetaWeightLearner   
        meta_path = os.path.join(ckpt_dir,"meta_learner.pt")
        self.meta_learner.save_checkpoint(meta_path)
        
        weights = (self.meta_learner.weights.detach().cpu().tolist())
        meta_json = {
            "step": self.meta_learner.step,
            "softmax_weights": weights,
            "raw_weights": (self.meta_learner.raw_weights.detach().cpu().tolist()),
            "interpretation": {
                "bc_weight": weights[0],
                "bs_weight": weights[1],
                "be_weight": weights[2],
                "nov_weight": weights[3],
            }
        }
        with open(os.path.join(ckpt_dir,"meta_weights.json"),"w") as f:
            json.dump(meta_json,f, indent=2 )
        with open( os.path.join(ckpt_dir,"loss_history.json"),"w") as f:
            json.dump(self.meta_learner.loss_history,f)
        
        # Save CoTAwareMemory        

        memory_path = os.path.join(ckpt_dir,"cot_memory.pkl")
        encoder_backup = self.memory.encoder
        try:
            self.memory.encoder = None
            with open(memory_path,"wb") as f:
                pickle.dump(self.memory,f,protocol=pickle.HIGHEST_PROTOCOL)
        finally:
            self.memory.encoder = encoder_backup
        print(f"[Checkpoint] Memory and MetaLearner "
            f"saved at step {state.global_step}")
        return control


#************************************************************************************************
#  Restore Checkpoint

def restore_memory(checkpoint: Optional[str],config: TrainConfig) -> CoTAwareMemory:
    if checkpoint is None:
        print("[Memory] Initializing new memory")
        return CoTAwareMemory(
            config=MemoryConfig(
                model_name=config.memory_model_name,
                n_clusters=config.n_clusters,
                recluster_interval=config.recluster_interval,
                warmup_steps=config.warmup_steps,
            )
        )
    memory_path = os.path.join(checkpoint,"cot_memory.pkl")
    if not os.path.exists(memory_path):
        raise FileNotFoundError(
            f"Checkpoint exists but memory file is missing: "
            f"{memory_path}. Refusing to silently initialize "
            f"a new memory state."
        )

    print(f"[Memory] Restoring from {memory_path}")
    with open(memory_path,"rb") as f:
        memory = pickle.load(f)
    # Restore the sentence encoder
    memory.encoder = None

    from sentence_transformers import SentenceTransformer
    memory.encoder = SentenceTransformer(memory.config.model_name)
    print(f"[Memory] Restored: "
        f"{memory.step_count} records, "
        f"{len(memory.clusters)} clusters")
    return memory


def restore_meta_learner( checkpoint: Optional[str],config: TrainConfig,log_file: str) -> MetaWeightLearner:

    meta = MetaWeightLearner( meta_update_interval=20,   lr=1e-3, log_every=100,  log_file=log_file)
    if checkpoint is None:
        print("[MetaWeight] Initializing new learner")
        return meta
    meta_path = os.path.join(checkpoint,"meta_learner.pt")
    if os.path.exists(meta_path):
        meta.load_checkpoint(meta_path)
        print(f"[MetaWeight] Full state restored: "
            f"step={meta.step}, "
            f"weights={meta.weights.detach().tolist()}")
        return meta

    # Backward compatibility with old checkpoints
    legacy_path = os.path.join(checkpoint,"meta_weights.json")
    if os.path.exists(legacy_path):
        warnings.warn(
            "Legacy checkpoint detected. Only raw weights "
            "can be restored; optimizer state and buffer "
            "are unavailable."
        )
        with open(legacy_path) as f:
            saved = json.load(f)
        with torch.no_grad():
            meta.raw_weights.copy_(torch.tensor(saved["raw_weights"], dtype=torch.float32 ) )
        loss_path = os.path.join(checkpoint,"loss_history.json")
        if os.path.exists(loss_path):
            with open(loss_path) as f:
                meta.loss_history = json.load(f)
        return meta

    raise FileNotFoundError(f"No MetaWeightLearner state found in {checkpoint}" )


# **************************************************
#  Reward Functions 

def build_reward_functions(memory: CoTAwareMemory,meta_learner: MetaWeightLearner,config: TrainConfig):
    adaptive_reward = AdaptiveMemoryReward(memory=memory, meta_learner=meta_learner,lambda2=config.lambda2,)
    reward_funcs = [
        correctness_reward,
        format_reward,
        length_penalty_reward,        
    ]
    def adaptive_reward_func(prompts, completions, answer, **kwargs):
        return adaptive_reward( prompts=prompts,completions=completions,answer=answer,**kwargs,)
    reward_funcs.append(adaptive_reward_func)

    if config.use_consistency:
        def scaled_consistency(prompts,completions,answer,**kwargs):
            raw = self_consistency_reward(prompts,completions,answer,**kwargs)
            return [config.lambda3 * value for value in raw]
        reward_funcs.append(scaled_consistency)
    return reward_funcs

#***********************************************************************
#  Training


def train(config: Optional[TrainConfig] = None):
    config = config or TrainConfig()       
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    os.makedirs(config.output_dir,exist_ok=True)

    model_short = config.model_name.split("/")[-1]
    meta_log_file = os.path.join(config.output_dir,f"meta_weight_log_{model_short}_seed{config.seed}.jsonl")
    
    # Find latest checkpoint  
    last_ckpt = get_last_checkpoint(config.output_dir)
    if last_ckpt:
        print(f"[Training] Checkpoint found: {last_ckpt}")
    else:
        print("[Training] Starting from scratch")
    
    # Restore memory and MetaWeightLearner
    

    memory = restore_memory(last_ckpt,config)

    meta_learner = restore_meta_learner(last_ckpt, config, meta_log_file)
    
    # Load dataset  
    if config.dataset_name == "gsm8k":
        train_data = get_gsm8k_dataset("train").shuffle(seed=config.seed)
        eval_data = get_gsm8k_dataset("test")
        max_prompt_len = 256
    else:
        raise ValueError(f"Unsupported dataset: {config.dataset_name}")
    
    dataset_size = len(train_data)
    steps_per_epoch = math.ceil(dataset_size / (config.batch_size * config.grad_accum))
    print(f"[Dataset] Size: {dataset_size}, " f"Steps per epoch: {steps_per_epoch}")  

    reward_funcs = build_reward_functions(memory,meta_learner,config)  

    training_args = GRPOConfig(
        output_dir=config.output_dir,
        learning_rate=config.learning_rate,
        adam_beta1=0.9,
        adam_beta2=0.99,
        weight_decay=0.1,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.grad_accum,
        num_generations=config.num_generations,
        max_prompt_length=max_prompt_len,
        max_completion_length=config.max_completion,
        max_grad_norm=0.1,
        bf16=config.bf16,
        logging_steps=1,
        save_steps=config.save_steps,
        report_to="tensorboard",
        use_vllm=config.use_vllm,
        vllm_gpu_memory_utilization=(config.vllm_gpu_memory_utilization),
        vllm_device="cuda:0",
    )
    
    # Load model

    model = AutoModelForCausalLM.from_pretrained(config.model_name,torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",device_map="auto",use_cache=False, resume_download=True,)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False  })
    print("[Model] Gradient checkpointing:",model.is_gradient_checkpointing)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    tokenizer.pad_token = tokenizer.eos_token
    trainer = GRPOTrainer(model=model,processing_class=tokenizer,reward_funcs=reward_funcs,args=training_args,train_dataset=train_data,eval_dataset=eval_data,)
    trainer.add_callback(SaveMemoryCallback(memory=memory, meta_learner=meta_learner))
    trainer.train(resume_from_checkpoint=last_ckpt)
    
    # Final outputs
    
    final_meta_path = os.path.join(config.output_dir,"meta_weights_final.json")

    final_meta = {
        "raw_weights": (meta_learner.raw_weights.detach().cpu().tolist()),
        "softmax_weights": (meta_learner.weights.detach().cpu().tolist()),
        "step": meta_learner.step,
        "loss_history": meta_learner.loss_history,
    }

    with open(final_meta_path,"w") as f:
        json.dump(final_meta,f,indent=2)

    # Save final memory and learner state
    final_memory_path = os.path.join(config.output_dir,"cot_memory_final.pkl")
    encoder_backup = memory.encoder

    try:
        memory.encoder = None
        with open(final_memory_path,"wb") as f:
            pickle.dump(memory,f,protocol=pickle.HIGHEST_PROTOCOL)

    finally:
        memory.encoder = encoder_backup
    meta_learner.save_checkpoint(os.path.join(config.output_dir,"meta_learner_final.pt"))

    print("[Training] Completed successfully.")
    return trainer



def main():

    import argparse
    parser = argparse.ArgumentParser(description="CoT-MRL Training")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--dataset",type=str,default="gsm8k")
    parser.add_argument("--epochs",type=int, default=1)
    parser.add_argument("--seed",type=int,default=2025)
    parser.add_argument("--bs",type=int,default=1)
    parser.add_argument("--gc",type=int,default=8)
    parser.add_argument("--max_len",type=int,default=300)
    parser.add_argument("--lambda1",type=float,default=1.0)
    parser.add_argument("--lambda2",type=float, default=0.3)
    parser.add_argument("--lambda3",type=float, default=0.1)
    parser.add_argument("--warmup_steps",type=int, default=100 )
    parser.add_argument("--n_clusters",type=int,default=20)
    parser.add_argument("--output",type=str,default="./outputs")
    parser.add_argument("--no_consistency",action="store_true")
    parser.add_argument("--save_steps",type=int, default=100)
    parser.add_argument("--no_vllm",action="store_true")
    args = parser.parse_args()

    config = TrainConfig(
        model_name=args.model,
        dataset_name=args.dataset,
        num_epochs=args.epochs,
        seed=args.seed,
        batch_size=args.bs,
        grad_accum=args.gc,
        max_completion=args.max_len,
        lambda1=args.lambda1,
        lambda2=args.lambda2,
        lambda3=args.lambda3,
        warmup_steps=args.warmup_steps,
        n_clusters=args.n_clusters,
        use_consistency=(not args.no_consistency),
        output_dir=args.output,
        save_steps=args.save_steps,
        use_vllm=(not args.no_vllm),
    )
    train(config)
if __name__ == "__main__":

    main()
