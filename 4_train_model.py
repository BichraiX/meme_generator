#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script for training the LLM with contrastive learning.
This script:
1. Loads the dataset with negative examples
2. Initializes the model with LoRA adapters
3. Trains the model using contrastive learning
4. Saves the trained model

Supports distributed training across multiple nodes using torch.distributed.run:
Example usage:
python -m torch.distributed.run --nproc_per_node=1 --nnodes=2 --node_rank=0 --master_addr="192.168.1.1" --master_port=12345 \
    meme_humor_model/scripts/4_train_model.py --distributed ...
"""

import os
import argparse
import pandas as pd
import json
import sys
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import socket

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.contrastive_trainer import ContrastiveTrainer

def setup_distributed(args):
    """
    Initialize the distributed environment
    """
    if args.distributed:
        print(f"Initializing distributed training...")
        # If launched with torch.distributed.run, use default initialization
        if os.environ.get("LOCAL_RANK") is not None:
            print(f"Using environment variables for distributed initialization")
            args.local_rank = int(os.environ.get("LOCAL_RANK", 0))
            args.world_size = int(os.environ.get("WORLD_SIZE", 1))
            args.rank = int(os.environ.get("RANK", 0))
        
        # Initialize distributed process group
        if not dist.is_initialized():
            if args.distributed_backend == "nccl":
                dist.init_process_group(backend=args.distributed_backend)
            else:
                dist.init_process_group(backend=args.distributed_backend)
        
        print(f"Distributed initialized: rank {args.rank}/{args.world_size} on {socket.gethostname()}")
        torch.cuda.set_device(args.local_rank)

def main(args):
    """Main function for model training"""
    # Setup distributed training if enabled
    if args.distributed:
        setup_distributed(args)
    
    # Set the device based on distributed settings or command line arg
    if args.distributed:
        device = f"cuda:{args.local_rank}"
        is_main_process = (args.rank == 0)
    else:
        device = args.device
        is_main_process = True
    
    if is_main_process:
        print(f"Starting model training...")
        print(f"Using base model: {args.model_name}")
        print(f"Training data: {args.train_data}")
        print(f"Validation data: {args.val_data}")
        print(f"Output directory: {args.output_dir}")
        print(f"Batch size: {args.batch_size}")
        print(f"Gradient accumulation steps: {args.gradient_accumulation_steps}")
        print(f"Effective batch size: {args.batch_size * args.gradient_accumulation_steps}")
        if args.distributed:
            print(f"Global batch size (across all processes): {args.batch_size * args.gradient_accumulation_steps * args.world_size}")
    
    # Create output directory if it doesn't exist and is main process
    if is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
        
        # Save training arguments
        with open(os.path.join(args.output_dir, 'training_args.json'), 'w') as f:
            json.dump(vars(args), f, indent=2)
    
    # Initialize trainer
    if is_main_process:
        print(f"Initializing trainer...")
        
    trainer = ContrastiveTrainer(
        model_name=args.model_name,
        output_dir=args.output_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        use_8bit=args.use_8bit,
        device=device,
        distributed=args.distributed,
        local_rank=args.local_rank if args.distributed else 0,
        world_size=args.world_size if args.distributed else 1,
        rank=args.rank if args.distributed else 0
    )
    
    # Train the model
    if is_main_process:
        print(f"Starting training...")
        
    trainer.train(
        train_data_path=args.train_data,
        eval_data_path=args.val_data if args.val_data else None,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        include_negatives=not args.no_contrastive,
        instruction=args.instruction,
        require_template=not args.no_template
    )
    
    if is_main_process:
        print("Training complete!")
        print(f"Model saved to {args.output_dir}")
    
    # Clean up distributed training
    if args.distributed and dist.is_initialized():
        dist.destroy_process_group()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LLM with contrastive learning")
    
    # Data arguments
    parser.add_argument("--train_data", type=str, default="meme_humor_model/data/processed/train_with_negatives.jsonl", 
                        help="Path to the training data file")
    parser.add_argument("--val_data", type=str, default="meme_humor_model/data/processed/val.jsonl",
                        help="Path to the validation data file (optional)")
    parser.add_argument("--output_dir", type=str, default="meme_humor_model/models/meme_description_model",
                        help="Directory to save the trained model")
    
    # Model arguments
    parser.add_argument("--model_name", type=str, default="mistralai/Mistral-7B-Instruct-v0.2",
                        help="Base model name")
    parser.add_argument("--instruction", type=str, default="Generate a humor-aware description for this meme:",
                        help="Instruction prefix for prompts")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to run on (for non-distributed training)")
    
    # LoRA arguments
    parser.add_argument("--lora_r", type=int, default=16,
                        help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32,
                        help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.05,
                        help="LoRA dropout")
    parser.add_argument("--use_8bit", action="store_true",
                        help="Use 8-bit quantization")
    
    # Training arguments
    parser.add_argument("--batch_size", type=int, default=2,
                        help="Batch size per GPU (reduce this if you encounter OOM errors)")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8,
                        help="Number of steps for gradient accumulation")
    parser.add_argument("--num_epochs", type=int, default=3,
                        help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=2e-5,
                        help="Learning rate")
    parser.add_argument("--warmup_ratio", type=float, default=0.03,
                        help="Ratio of warmup steps")
    parser.add_argument("--no_contrastive", action="store_true",
                        help="Disable contrastive learning (use only causal LM loss)")
    parser.add_argument("--no_template", action="store_true",
                        help="Disable template requirement")
    
    # Distributed training arguments
    parser.add_argument("--distributed", action="store_true",
                        help="Enable distributed training")
    parser.add_argument("--local_rank", type=int, default=0,
                        help="Local rank for distributed training")
    parser.add_argument("--rank", type=int, default=0,
                        help="Global rank for distributed training")
    parser.add_argument("--world_size", type=int, default=1,
                        help="World size for distributed training")
    parser.add_argument("--distributed_backend", type=str, default="nccl",
                        help="Distributed backend to use (nccl, gloo, etc.)")
    
    args = parser.parse_args()
    
    main(args) 
