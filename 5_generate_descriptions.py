#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Enhanced script for generating Flux-optimized meme descriptions.
This script:
1. Loads the trained LoRA adapter model
2. Takes input meme captions interactively from the terminal
3. Determines the humor style automatically using the same model
4. Uses enhanced chain-of-thought to pick the appropriate prompt style
5. Generates detailed, visual-focused descriptions optimized for Flux image generation
6. Adds specific image generation guidance tailored to each humor style
7. Can directly generate images using the FLUX model with the generated descriptions
"""

import os
import sys
import argparse
import torch
from tqdm import tqdm
import json
import re
import random
import datetime
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download, model_info
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from PIL import Image
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer,
    CLIPTextModel,
    CLIPTokenizer
)
from peft import PeftModel, PeftConfig
import glob

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optimum.quanto import freeze, qfloat8, quantize
from diffusers import FlowMatchEulerDiscreteScheduler, AutoencoderKL
from diffusers.models.transformers.transformer_flux import FluxTransformer2DModel
from diffusers.pipelines.flux.pipeline_flux import FluxPipeline
from transformers import T5EncoderModel, T5TokenizerFast

# ========================
# CONFIGURATION PARAMETERS
# ========================

# Base model directory
BASE_MODEL_DIR = "/Data/amine.chraibi/models"  # Fixed path

# Check if base directory exists and is writable
try:
    os.makedirs(BASE_MODEL_DIR, exist_ok=True)
    if not os.access(BASE_MODEL_DIR, os.W_OK):
        print(f"⚠️ Warning: {BASE_MODEL_DIR} is not writable. Using temporary directory instead.")
        BASE_MODEL_DIR = os.path.join(os.path.expanduser("~"), "flux_models")
        os.makedirs(BASE_MODEL_DIR, exist_ok=True)
        print(f"Created temporary directory at {BASE_MODEL_DIR}")
except Exception as e:
    print(f"⚠️ Warning: Could not access or create {BASE_MODEL_DIR}: {e}")
    print("Using temporary directory instead.")
    BASE_MODEL_DIR = os.path.join(os.path.expanduser("~"), "flux_models")
    os.makedirs(BASE_MODEL_DIR, exist_ok=True)
    print(f"Created temporary directory at {BASE_MODEL_DIR}")

# Model path
MODEL_PATH = "./llm"

# Flux model paths and parameters
FLUX_BASE_MODEL_PATH = os.path.join(BASE_MODEL_DIR, "FLUX.1-dev")
FLUX_FINETUNED_MODEL_PATH = os.path.join(BASE_MODEL_DIR, "simpletuner-lora-meme")
FLUX_OUTPUT_DIR = "generated_images"
FLUX_HF_MODEL_ID = "black-forest-labs/FLUX.1-dev"  # Hugging Face Hub model ID

# Verify the model ID is valid
try:
    # Check if model ID exists on Hugging Face Hub
    model_info(FLUX_HF_MODEL_ID)
except Exception as e:
    print(f"⚠️ Warning: Could not verify model ID {FLUX_HF_MODEL_ID}: {e}")
    print("Will attempt to use the ID as provided, but downloads may fail.")
    print("If downloads fail, please check the model ID or use a different model.")

# Image generation guidance components for Flux
IMAGE_STYLES = {
    "nihilistic": {
        "visual_tone": ["desaturated", "muted colors", "gritty texture", "film grain", "slight vignette", "faded", "high contrast"],
        "composition": ["close-up on tired face", "empty spaces", "isolated figure", "dutch angle", "overhead shot", "wide angle on small subject"],
        "lighting": ["harsh shadows", "dim lighting", "side lighting", "dramatic contrast", "underexposed", "blue tint"]
    },
    "absurdist": {
        "visual_tone": ["highly saturated", "vivid colors", "surreal", "deep-fried", "distorted", "glitchy", "corrupted", "oversharpened"],
        "composition": ["chaotic arrangement", "impossible perspective", "objects floating in space", "nonsensical scale", "bizarre juxtapositions"],
        "lighting": ["unnatural lighting", "multiple light sources", "rainbow gradients", "color shifts", "neon glow", "psychedelic patterns"]
    },
    "relatable": {
        "visual_tone": ["natural colors", "slightly warm tones", "clean", "sharp focus", "realistic", "everyday aesthetic"],
        "composition": ["medium shot", "rule of thirds", "centered subject", "eye-level perspective", "clear facial expressions"],
        "lighting": ["natural lighting", "soft shadows", "even lighting", "slightly warm", "indoor lighting", "daylight"]
    },
    "self_deprecating": {
        "visual_tone": ["slightly desaturated", "soft focus", "gentle contrast", "warm tones", "relatable aesthetic"],
        "composition": ["focus on facial expression", "slightly exaggerated poses", "downward angle", "subject appearing small"],
        "lighting": ["dramatic on face", "slightly shadowed", "highlight on expression", "flattering but realistic"]
    },
    "programmer": {
        "visual_tone": ["blue-tinted", "screen glow", "digital aesthetic", "clean lines", "minimal", "technical"],
        "composition": ["person in front of screens", "close-up of frustrated face", "hands on keyboard", "surrounded by code"],
        "lighting": ["screen glow", "dark room with monitor light", "blue light", "low ambient lighting", "desk lamp"]
    },
    "dark": {
        "visual_tone": ["high contrast", "dramatic", "slightly desaturated", "dark shadows", "ominous", "tense"],
        "composition": ["dynamic angles", "uncomfortable closeups", "contrast between elements", "dramatic framing"],
        "lighting": ["harsh shadows", "dramatic rim lighting", "single light source", "partial darkness", "spotlight effect"]
    }
}

# Define multiple instruction styles for different contexts
INSTRUCTION_STYLES = {
    "nihilistic": """You are a deeply cynical, chronically online person describing an ironic meme. Your description should:
- Be explicitly nihilistic and the OPPOSITE of triumphant or inspirational
- Include cynical commentary that acknowledges life's pointlessness and absurdity
- Use a tone that's deadpan, sarcastic, and completely devoid of sincere emotion
- Feature visual elements that highlight the soul-crushing mundanity of existence
- Embrace the existential dread that the meme is actually commenting on
- Describe specific details about lighting, expressions, and composition that convey emptiness""",

    "absurdist": """You are describing a completely absurd, surreal meme that defies all logic. Your description should:
- Include bizarre, non-sequitur elements that make no logical sense
- Feature random objects placed in completely inappropriate contexts
- Use deliberately jarring visual juxtapositions that create cognitive dissonance
- Incorporate deep-fried aesthetic elements and visual artifacts
- Reference the deliberately low-quality, chaotic nature of absurdist memes
- Include specific distortions, color effects, and surreal lighting choices""",

    "relatable": """You are describing a painfully relatable meme that hits too close to home. Your description should:
- Focus on the exaggerated facial expressions that convey everyday frustration
- Highlight the universal experience being mocked
- Include specific details that make the viewer think "that's literally me"
- Feature the resigned acceptance of life's minor annoyances
- Balance humor with the underlying commentary on shared human experiences
- Pay attention to realistic lighting, natural poses, and clear expressions""",

    "self_deprecating": """You are describing a self-deprecating meme about personal failure. Your description should:
- Feature a protagonist who is clearly their own worst enemy
- Include visual elements showing defeat, failure, or incompetence
- Highlight the irony of the situation with a knowing, resigned tone
- Focus on the humorous contrast between expectation and reality
- Capture the specific facial expressions that communicate "I've made a huge mistake"
  but in a way that's deliberately funny
- Emphasize body language, posture, and composition that shows the subject's defeat""",

    "programmer": """You are describing a programmer humor meme that only coders would understand. Your description should:
- Include specific references to programming languages, bugs, or development tools
- Feature visual elements showing the absurdity of code or development workflows
- Highlight the love-hate relationship developers have with technology
- Include visual metaphors for well-known programming concepts or frustrations
- Use elements that would make non-programmers confused but make developers laugh knowingly
- Include details about screens, computer setups, and the blue light aesthetic""",
  
    "dark": """You are describing a dark humor meme that walks the line of acceptability. Your description should:
- Feature imagery that transforms dark subjects into unexpected comedy
- Include stark contrasts between serious situations and inappropriate reactions
- Highlight the subversive nature of finding humor in the forbidden
- Use visual elements that create deliberate discomfort for comedic effect
- Acknowledge the social transgression while emphasizing the satirical intent
- Include details about dramatic lighting, tense compositions, and contrast"""
}

# Expanded templates with modern memes
TEMPLATES = {
    "distracted boyfriend": ["distracted boyfriend", "guy looking", "cheating boyfriend"],
    "drake": ["drake", "hotline bling"],
    "expanding brain": ["expanding brain", "galaxy brain"],
    "woman yelling at cat": ["woman yelling", "cat at dinner"],
    "confused math lady": ["confused lady", "math lady", "confused woman"],
    "explaining": ["explaining to", "explain to mom"],
    "disaster girl": ["disaster girl", "girl smiling"],
    "success kid": ["success kid", "fist pump"],
    "galaxy brain": ["galaxy brain", "expanding brain"],
    "this is fine": ["this is fine", "dog in fire"],
    # Added modern templates
    "trade offer": ["trade offer", "i receive", "you receive"],
    "waiting skeleton": ["waiting", "skeleton", "still waiting"],
    "always has been": ["always has been", "astronaut gun"],
    "stonks": ["stonks", "not stonks", "man in suit"],
    "nobody/me": ["nobody:", "not a soul:", "me:"],
    "side-eye": ["side eye", "side-eye", "side glance"],
    "chad": ["average", "enjoyer", "fan vs chad", "gigachad"],
    "two buttons": ["sweating", "two buttons", "difficult choice"],
    "surprised pikachu": ["surprised pikachu", "shocked pikachu"],
    "they don't know": ["they don't know", "party corner"],
    "uno reverse": ["uno reverse", "no u", "reverse card"]
}

# Character expression mappings
EXPRESSION_PATTERNS = {
    r'\b(frustrat|annoyed|irritated|angry|mad)\b': "frustrated expression, furrowed brows, tense jaw, visible annoyance",
    r'\b(shock|surprise|surprised|wtf|what the)\b': "wide eyes, raised eyebrows, open mouth, shocked expression, stunned posture",
    r'\b(happy|joy|excited|woohoo|yay)\b': "wide smile, bright eyes, joyful expression, energetic posture, beaming face",
    r'\b(sad|depress|upset|lonely)\b': "downturned mouth, sad eyes, slumped posture, dejected appearance, gloomy expression",
    r'\b(confus|puzzled|what\?)\b': "tilted head, furrowed brow, squinting eyes, confused expression, visible bewilderment",
    r'\b(awkward|cringe|embarrass)\b': "awkward smile, averted gaze, tense posture, uncomfortable stance, blushing cheeks",
    r'\b(tired|exhausted|sleep|nap)\b': "heavy eyelids, yawning, slouched posture, baggy eyes, exhausted appearance",
    r'\b(suspicious|doubt|not sure|hmm)\b': "raised eyebrow, skeptical expression, side glance, questioning look, arms crossed"
}

# Function to check and download models as needed
def ensure_models_exist(base_model_dir=BASE_MODEL_DIR, force_download=False):
    """
    Checks if required models exist in the specified directory and downloads them if they don't
    
    Args:
        base_model_dir: Directory to check/download models to
        force_download: If True, download models even if they exist locally
    """
    # Make sure the base model directory exists
    os.makedirs(base_model_dir, exist_ok=True)
    print(f"Using models directory: {base_model_dir}")
    
    print("\n=== Model Verification Process (1/4): Checking Mistral Model ===")
    # Download Mistral base model first
    mistral_model_id = "mistralai/Mistral-7B-Instruct-v0.2"
    mistral_path = os.path.join(base_model_dir, "Mistral-7B-Instruct-v0.2")
    
    if force_download or not os.path.exists(mistral_path) or not os.path.exists(os.path.join(mistral_path, "config.json")):
        if force_download:
            print(f"Force downloading Mistral base model to {mistral_path}")
        else:
            print(f"Mistral base model not found at {mistral_path} or incomplete")
        
        print(f"Downloading Mistral model from Hugging Face Hub to {mistral_path}...")
        os.makedirs(mistral_path, exist_ok=True)
        
        try:
            snapshot_download(
                repo_id=mistral_model_id,
                local_dir=mistral_path,
                local_dir_use_symlinks=False,
                resume_download=True,
                force_download=force_download
            )
            print(f"✅ Mistral base model downloaded to {mistral_path}")
        except Exception as e:
            print(f"❌ Error downloading Mistral model: {e}")
            print(f"You can try downloading directly with: huggingface-cli download {mistral_model_id} --local-dir {mistral_path}")
    else:
        print(f"✅ Mistral base model found at {mistral_path}")
    
    print("\n=== Model Verification Process (2/4): Checking FLUX Model ===")
    # Check for FLUX base model
    flux_base_model_path = os.path.join(base_model_dir, "FLUX.1-dev")
    if force_download or not os.path.exists(flux_base_model_path) or not os.listdir(flux_base_model_path):
        if force_download:
            print(f"Force downloading FLUX model to {flux_base_model_path}")
        else:
            print(f"FLUX base model not found at {flux_base_model_path}")
        
        print(f"Downloading FLUX model from Hugging Face Hub...")
        try:
            # Download the FLUX model with additional error handling
            try:
                # Test if the model exists first
                model_info(FLUX_HF_MODEL_ID)
                
                # Use keep_files=True to ensure partial downloads aren't deleted
                snapshot_download(
                    repo_id=FLUX_HF_MODEL_ID,
                    local_dir=flux_base_model_path,
                    local_dir_use_symlinks=False,
                    revision="main",
                    keep_files=True
                )
                print(f"✅ FLUX model downloaded to {flux_base_model_path}")
            except Exception as specific_e:
                # If the specific model fails, try a different one
                print(f"Error with specified model ID: {specific_e}")
                print("Trying alternative model: 'stabilityai/flux-1'...")
                try:
                    snapshot_download(
                        repo_id="stabilityai/flux-1",
                        local_dir=flux_base_model_path,
                        local_dir_use_symlinks=False,
                        revision="main",
                        keep_files=True
                    )
                    print(f"✅ Alternative FLUX model downloaded to {flux_base_model_path}")
                except Exception as alt_e:
                    raise Exception(f"Also failed with alternative model: {alt_e}")
        except Exception as e:
            print(f"❌ Error downloading FLUX model: {e}")
            print("Please download the model manually or check your internet connection.")
            print(f"You can try downloading directly with: huggingface-cli download {FLUX_HF_MODEL_ID} --local-dir {flux_base_model_path}")
            return False
    else:
        print(f"✅ FLUX base model found at {flux_base_model_path}")
    
    print("\n=== Model Verification Process (3/4): Checking CLIP Models ===")
    # Check for CLIP models
    clip_model_path = os.path.join(base_model_dir, "clip-vit-large-patch14")
    if force_download or not os.path.exists(clip_model_path) or not os.listdir(clip_model_path):
        if force_download:
            print(f"Force downloading CLIP models to {clip_model_path}")
        else:
            print(f"CLIP models not found at {clip_model_path}")
        
        print(f"Downloading CLIP models from Hugging Face Hub...")
        try:
            # Download CLIP models with additional error handling
            try:
                snapshot_download(
                    repo_id="openai/clip-vit-large-patch14",
                    local_dir=clip_model_path,
                    local_dir_use_symlinks=False,
                    keep_files=True
                )
                print(f"✅ CLIP models downloaded to {clip_model_path}")
            except Exception as specific_e:
                # If snapshot_download fails, try individual component downloads
                print(f"Error with bulk download: {specific_e}")
                print("Trying individual component downloads...")
                
                os.makedirs(clip_model_path, exist_ok=True)
                
                # Load models directly which will download them to cache
                temp_tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
                temp_model = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14")
                
                # Save to our target directory
                temp_tokenizer.save_pretrained(clip_model_path)
                temp_model.save_pretrained(clip_model_path)
                
                print(f"✅ CLIP models downloaded and saved to {clip_model_path}")
        except Exception as e:
            print(f"⚠️ Error downloading CLIP models: {e}")
            print("Will attempt to download at runtime instead.")
    else:
        print(f"✅ CLIP models found at {clip_model_path}")
    
    print("\n=== Model Verification Process (4/4): Checking LoRA Weights ===")
    # Check for LoRA weights (these might not be publicly available, so just log if missing)
    flux_lora_path = os.path.join(base_model_dir, "simpletuner-lora-meme")
    if not os.path.exists(flux_lora_path) or not os.listdir(flux_lora_path):
        print(f"⚠️ FLUX LoRA weights not found at {flux_lora_path}")
        print("Will proceed with base model only. If you have LoRA weights, place them in this directory.")
    else:
        print(f"✅ FLUX LoRA weights found at {flux_lora_path}")
    
    # Check for LLM model
    llm_model_path = MODEL_PATH
    if not os.path.exists(llm_model_path) or not os.listdir(llm_model_path):
        print(f"⚠️ LLM model not found at {llm_model_path}")
        print("This script requires a fine-tuned LLM model for generating descriptions.")
        print("Please ensure the model is available or use a different model path with --model argument.")
    else:
        print(f"✅ LLM model found at {llm_model_path}")
    
    # Check for the base Mistral model for the LoRA adapter
    try:
        # First, check if the LLM model exists so we can get the base model path
        if os.path.exists(llm_model_path):
            # Get the base model name from the LoRA config
            config = PeftConfig.from_pretrained(llm_model_path)
            base_model_name = config.base_model_name_or_path
            
            # Check if the base model config points to a HuggingFace repo
            if not os.path.exists(base_model_name) and "mistralai" in base_model_name.lower():
                print(f"LoRA adapter config points to HuggingFace repo: {base_model_name}")
                print(f"Updating adapter config to use local Mistral path: {mistral_path}")
                
                # Update the adapter config to use our local Mistral path
                original_path = config.base_model_name_or_path
                config.base_model_name_or_path = mistral_path
                config.save_pretrained(llm_model_path)
                print(f"✅ Updated LoRA adapter config to use local base model path")
                print(f"   Changed from: {original_path}")
                print(f"   Changed to:   {mistral_path}")
    except Exception as e:
        print(f"⚠️ Error checking/updating base Mistral model in adapter config: {e}")
    
    print("\n=== Model Verification Complete ===")
    return True

def load_model(model_path=MODEL_PATH, use_base_model=False, use_base_dir=BASE_MODEL_DIR):
    """
    Load the language model for generating descriptions
    """
    # Main try/except block for the entire function
    try:
        if use_base_model:
            # Use base model without adapters - useful for testing or when adapters unavailable
            print(f"Loading base model from specified directory or downloading to: {use_base_dir}")
            
            # Always use this specific model ID for base model
            model_id = "mistralai/Mistral-7B-Instruct-v0.2"
            
            # Always check/create directory in our specified base dir
            mistral_path = os.path.join(use_base_dir, "Mistral-7B-Instruct-v0.2")
            
            # Create the directory if it doesn't exist
            os.makedirs(mistral_path, exist_ok=True)
            
            # Check if model is already downloaded
            if os.path.exists(os.path.join(mistral_path, "config.json")):
                print(f"Found existing Mistral model at: {mistral_path}")
            else:
                print(f"Downloading Mistral model to: {mistral_path}")
                # Force download to our specific directory and NOT to cache
                try:
                    snapshot_download(
                        repo_id=model_id,
                        local_dir=mistral_path,
                        local_dir_use_symlinks=False,
                        revision="main"
                    )
                    print(f"✅ Mistral model downloaded to {mistral_path}")
                except Exception as e:
                    print(f"Error downloading with snapshot_download: {e}")
                    print("Trying alternative download method...")
                    
                    # Use huggingface_hub's download_from_pretrained but force local_dir
                    from huggingface_hub import snapshot_download
                    
                    # Try with snapshot_download directly
                    snapshot_download(
                        repo_id=model_id,
                        local_dir=mistral_path,
                        local_dir_use_symlinks=False,
                        resume_download=True,
                        force_download=True
                    )
                    print(f"✅ Mistral model downloaded to {mistral_path}")
            
            # Load from our exact local path - no HF Hub
            print(f"Loading base model directly from: {mistral_path}")
            tokenizer = AutoTokenizer.from_pretrained(
                mistral_path, 
                padding_side="left", 
                truncation_side="left",
                trust_remote_code=True,
                local_files_only=True  # Only use local files
            )
            
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    mistral_path,
                    load_in_8bit=True,
                    device_map="auto",
                    torch_dtype=torch.float16,
                    trust_remote_code=True,
                    local_files_only=True  # Only use local files
                )
            except Exception as e:
                print(f"Error loading model with 8-bit quantization: {e}")
                print("Trying without quantization...")
                
                model = AutoModelForCausalLM.from_pretrained(
                    mistral_path,
                    device_map="auto",
                    trust_remote_code=True,
                    local_files_only=True  # Only use local files
                )
        else:
            # Try loading the fine-tuned model
            try:
                # First check if the path exists
                if not os.path.exists(model_path):
                    print(f"Model path does not exist: {model_path}")
                    print("Falling back to base model...")
                    return load_model(model_path, use_base_model=True, use_base_dir=use_base_dir)
                
                print(f"Loading LoRA adapter from: {model_path}")
                
                # Get the base model name from the LoRA config
                config = PeftConfig.from_pretrained(model_path)
                base_model_name = config.base_model_name_or_path
                
                # If the base_model_name is a HF Hub ID, we need to download it to our specific directory
                if not os.path.exists(base_model_name) and "mistralai" in base_model_name.lower():
                    # Always use our specific directory
                    mistral_path = os.path.join(use_base_dir, "Mistral-7B-Instruct-v0.2")
                    
                    # Create the directory if it doesn't exist
                    os.makedirs(mistral_path, exist_ok=True)
                    
                    # Check if model is already downloaded
                    if not os.path.exists(os.path.join(mistral_path, "config.json")):
                        print(f"Downloading base model to: {mistral_path}")
                        # Force download to our specific directory
                        try:
                            snapshot_download(
                                repo_id=base_model_name,
                                local_dir=mistral_path,
                                local_dir_use_symlinks=False,
                                resume_download=True
                            )
                            print(f"✅ Base model downloaded to {mistral_path}")
                        except Exception as e:
                            print(f"Error downloading with snapshot_download: {e}")
                            print("Trying alternative download method...")
                            
                            from huggingface_hub import snapshot_download
                            
                            # Try with snapshot_download directly
                            snapshot_download(
                                repo_id=base_model_name,
                                local_dir=mistral_path,
                                local_dir_use_symlinks=False,
                                resume_download=True,
                                force_download=True
                            )
                            print(f"✅ Base model downloaded to {mistral_path}")
                    else:
                        print(f"Found existing base model at: {mistral_path}")
                    
                    # Update the base model path
                    base_model_name = mistral_path
                    
                    # Update the config to use this local path
                    config.base_model_name_or_path = mistral_path
                    config.save_pretrained(model_path)
                    print(f"✅ Updated LoRA adapter config to use local base model path: {mistral_path}")
                
                # Load tokenizer and model
                print(f"Loading base model from: {base_model_name}")
                tokenizer = AutoTokenizer.from_pretrained(
                    base_model_name, 
                    padding_side="left", 
                    truncation_side="left",
                    trust_remote_code=True,
                    local_files_only=True  # Only use local files
                )
                
                # Try loading with 8-bit quantization first
                try:
                    model = AutoModelForCausalLM.from_pretrained(
                        base_model_name,
                        load_in_8bit=True,
                        device_map="auto",
                        torch_dtype=torch.float16,
                        trust_remote_code=True,
                        local_files_only=True  # Only use local files
                    )
                except Exception as e:
                    print(f"Error loading with 8-bit quantization: {e}")
                    print("Trying without quantization...")
                    
                    # Fallback to loading without quantization
                    model = AutoModelForCausalLM.from_pretrained(
                        base_model_name,
                        device_map="auto",
                        trust_remote_code=True,
                        local_files_only=True  # Only use local files
                    )
                
                # Load LoRA adapter
                print(f"Applying LoRA adapter from: {model_path}")
                model = PeftModel.from_pretrained(
                    model,
                    model_path,
                    device_map="auto",
                    torch_dtype=torch.float16
                )
            except Exception as e:
                print(f"Error loading LoRA model: {e}")
                print("Falling back to base model...")
                return load_model(model_path, use_base_model=True, use_base_dir=use_base_dir)
        
        # Set special tokens and BOS/EOS
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        return model, tokenizer
    except Exception as e:
        print(f"Fatal error in load_model: {e}")
        raise

def detect_template(caption):
    """Detect the meme template from the caption with enhanced pattern matching"""
    caption_lower = caption.lower()
    
    # Check for exact matches first
    for template_name, keywords in TEMPLATES.items():
        for keyword in keywords:
            if keyword.lower() in caption_lower:
                return template_name
    
    # Secondary pattern matching for template structures
    if re.search(r'nobody:.*me:', caption_lower, re.DOTALL):
        return "nobody/me"
    
    if ":" in caption_lower and ("when" in caption_lower or "how" in caption_lower):
        parts = caption_lower.split(":")
        if len(parts) == 2 and len(parts[0].split()) <= 3:
            # This matches the pattern of short setup followed by colon
            # Common in many meme templates like "me: " or "my brain: "
            for template in ["drake", "expanding brain", "side-eye"]:
                # Pick a likely template based on context
                if "brain" in caption_lower:
                    return "expanding brain"
                if "looking" in caption_lower or "staring" in caption_lower:
                    return "side-eye"
            return "drake"  # Default to common template
    
    return None

def classify_humor(model, tokenizer, caption, template=None):
    """
    Enhanced humor classifier that uses more detailed style detection
    and includes specialized tags for Flux optimization
    """
    # Define expanded humor styles with more nuanced categories
    humor_styles = [
        "contrast (Expectation vs. Reality, Juxtaposition)",
        "absurdist (Bizarre, Illogical, Random)",
        "wordplay (Puns, Double Meanings)",
        "observational (Relatable Situations, Common Experiences)",
        "relatable (Daily Struggles, Personal Reactions)",
        "nihilistic (Existential, Dark, Cynical)",
        "self-deprecating (Personal Failure, Self-Mockery)",
        "programmer (Code, Technical, Computer-Related)",
        "sarcastic (Ironic, Dry, Deadpan)",
        "meta (Self-Referential, Breaking the Fourth Wall)"
    ]
    
    # Create enhanced prompt with more context
    instruction = "Analyze and classify the humor style of this meme caption. Consider the tone, subject matter, and structure:"
    if template:
        prompt = f"""{instruction}

Caption: {caption}
Template: {template}

Available humor styles:
- {humor_styles[0]}
- {humor_styles[1]}
- {humor_styles[2]}
- {humor_styles[3]}
- {humor_styles[4]}
- {humor_styles[5]}
- {humor_styles[6]}
- {humor_styles[7]}
- {humor_styles[8]}
- {humor_styles[9]}

First, analyze what makes this caption funny. Then determine the primary humor style:"""
    else:
        prompt = f"""{instruction}

Caption: {caption}

Available humor styles:
- {humor_styles[0]}
- {humor_styles[1]}
- {humor_styles[2]}
- {humor_styles[3]}
- {humor_styles[4]}
- {humor_styles[5]}
- {humor_styles[6]}
- {humor_styles[7]}
- {humor_styles[8]}
- {humor_styles[9]}

First, analyze what makes this caption funny. Then determine the primary humor style:"""
    
    # Tokenize input
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    # Generate with slightly higher temperature to allow for more nuanced responses
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,  # Allow for a bit more analysis
            temperature=0.3,    # Slightly higher but still controlled
            top_p=0.9,
            do_sample=True
        )
    
    # Decode and extract the generated humor style
    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    analysis = full_output[len(prompt):].strip()
    
    # Extract the style name from the analysis
    valid_styles = ['contrast', 'absurdist', 'wordplay', 'observational', 'relatable', 
                    'nihilistic', 'self-deprecating', 'programmer', 'sarcastic', 'meta']
    
    # Look for style keywords in the analysis
    detected_style = None
    for style in valid_styles:
        if style.lower() in analysis.lower():
            detected_style = style
            break
    
    if not detected_style:
        # Secondary pass - look for related terms
        style_synonyms = {
            'contrast': ['juxtaposition', 'versus', 'compared', 'difference'],
            'absurdist': ['absurd', 'nonsensical', 'surreal', 'bizarre', 'random'],
            'wordplay': ['pun', 'double meaning', 'play on words'],
            'observational': ['observation', 'notice', 'everyday'],
            'relatable': ['relate', 'common', 'everyday', 'everyone'],
            'nihilistic': ['nihilism', 'existential', 'meaningless', 'pointless'],
            'self-deprecating': ['self-deprecation', 'self-mockery', 'making fun of oneself'],
            'programmer': ['coding', 'developer', 'software', 'computer'],
            'sarcastic': ['sarcasm', 'ironic', 'irony', 'dry humor'],
            'meta': ['self-referential', 'fourth wall', 'about memes']
        }
        
        for style, synonyms in style_synonyms.items():
            for synonym in synonyms:
                if synonym.lower() in analysis.lower():
                    detected_style = style
                    break
            if detected_style:
                break
    
    # Default if still not detected
    if not detected_style:
        detected_style = "relatable"  # Most common fallback
    
    # Convert to our humor style format
    style_mapping = {
        'contrast': 'contrast humor',
        'absurdist': 'absurdist humor',
        'wordplay': 'wordplay humor',
        'observational': 'observational humor',
        'relatable': 'relatable humor',
        'nihilistic': 'nihilistic humor',
        'self-deprecating': 'self-deprecating humor',
        'programmer': 'programmer humor',
        'sarcastic': 'sarcastic humor',
        'meta': 'meta humor'
    }
    
    return style_mapping.get(detected_style, 'relatable humor'), analysis

def select_instruction_style(caption, template, humor_style, analysis=None):
    """
    Enhanced chain-of-thought reasoning to select the most appropriate instruction style 
    based on multiple signals with improved pattern matching
    """
    # Initialize a scoring system for different styles
    style_scores = {
        "programmer": 0,
        "nihilistic": 0, 
        "absurdist": 0,
        "self_deprecating": 0,
        "relatable": 0,
        "dark": 0
    }
    
    # Process caption text
    caption_lower = caption.lower()
    
    # 1. Check for code/programming references - expanded list
    programming_indicators = [
        "code", "coding", "program", "bug", "computer", "algorithm", "software", "developer", 
        "debugging", "git", "css", "javascript", "python", "404", "stackoverflow", "compiler", 
        "syntax error", "java", "html", "frontend", "backend", "database", "sql", "api", 
        "localhost", "npm", "package", "github", "merge conflict", "pull request", 
        "production", "dev", "vim", "ide", "vscode", "intellij", "plugin", "extension",
        "framework", "library", "dependency", "docker", "kubernetes", "cloud", "server"
    ]
    
    prog_count = sum(1 for word in programming_indicators if word in caption_lower)
    style_scores["programmer"] += prog_count * 2  # Higher weight for programming terms
    
    # 2. Check for nihilistic/dark themes - expanded list
    nihilistic_indicators = [
        "dying", "death", "hate", "kill", "life is", "existence", "meaningless", "pointless", 
        "why bother", "give up", "depression", "sad", "miserable", "void", "empty", "doom", 
        "bleak", "cruel", "suffering", "despair", "dystopian", "futile", "inevitable", 
        "entropy", "abyss", "darkness", "hopeless", "dread", "existential", "crisis",
        "never-ending", "pain", "agony", "torment", "hell", "purgatory", "limbo",
        "society", "collapse", "end", "apocalypse", "late stage", "capitalism"
    ]
    
    nihil_count = sum(1 for word in nihilistic_indicators if word in caption_lower)
    style_scores["nihilistic"] += nihil_count * 1.5
    style_scores["dark"] += nihil_count * 0.5  # Some overlap with dark humor
    
    # 3. Check for absurdist elements - expanded list
    absurdist_indicators = [
        "random", "makes no sense", "wtf", "what the", "absolutely nobody", "nobody asked", 
        "cursed", "bizarre", "3am", "dreams", "surreal", "aliens", "conspiracy theory", 
        "illuminati", "alternate reality", "parallel universe", "glitch", "simulation", 
        "matrix", "interdimensional", "time traveler", "multiverse", "quantum", "reality", 
        "breaking", "cursed", "blessed", "deep fried", "nuked", "ascended", "transcended",
        "void", "cosmic", "no context", "wait what", "???", "beyond comprehension",
        "entity", "being", "creature", "otherworldly", "dimension", "timeline"
    ]
    
    absurd_count = sum(1 for word in absurdist_indicators if word in caption_lower)
    style_scores["absurdist"] += absurd_count * 1.5
    
    # 4. Check for self-deprecating patterns - expanded list
    self_deprecating_indicators = [
        "me trying", "i can't", "fail", "my life", "i'm so bad", "i am so", "myself", 
        "i give up", "i'm a mess", "my attempt", "when i try", "my skills", "i thought i could", 
        "my brain", "my last braincell", "my anxiety", "messing up", "my mental health",
        "my focus", "my attention span", "my career", "my future", "my potential", 
        "adulting", "procrastination", "my ambition", "my motivation", "trying to function", 
        "pretending to", "fake it", "imposter syndrome", "how i look", "expectation vs reality"
    ]
    
    self_dep_count = sum(1 for phrase in self_deprecating_indicators if phrase in caption_lower)
    style_scores["self_deprecating"] += self_dep_count * 1.5
    
    # 5. Check for dark humor indicators
    dark_indicators = [
        "dark", "twisted", "offensive", "controversial", "taboo", "morbid", "gallows humor",
        "disturbing", "unsettling", "inappropriate", "edgy", "wrong", "shouldn't laugh",
        "controversial", "sensitive topic", "dead baby", "tragedy", "disaster", "forbidden"
    ]
    
    dark_count = sum(1 for word in dark_indicators if word in caption_lower)
    style_scores["dark"] += dark_count * 2
    
    # 6. Analyze sentence structure patterns
    if "nobody:" in caption_lower or "no one:" in caption_lower:
        style_scores["absurdist"] += 2
    
    if "me:" in caption_lower or "also me:" in caption_lower:
        style_scores["self_deprecating"] += 2
    
    if ":" in caption_lower and ("expectation" in caption_lower or "reality" in caption_lower):
        style_scores["relatable"] += 2
    
    # 7. Give points to relatable by default to serve as fallback
    style_scores["relatable"] += 1
    
    # 8. Consider the detected humor style
    style_mapping = {
        "programmer humor": "programmer",
        "dark humor": "dark",
        "absurdist humor": "absurdist",
        "self-deprecating humor": "self_deprecating",
        "relatable humor": "relatable",
        "sarcastic humor": "nihilistic",
        "comparative humor": "relatable",
        "nihilistic humor": "nihilistic",
        "contrast humor": "relatable",
        "wordplay humor": "relatable",
        "observational humor": "relatable",
        "meta humor": "absurdist"
    }
    
    # Add points based on the classified humor style
    if humor_style in style_mapping:
        mapped_style = style_mapping[humor_style]
        style_scores[mapped_style] += 3  # Strong signal from classifier
    
    # Parse the humor style to extract the base type if not directly mapped
    if humor_style not in style_mapping:
        for key, value in style_mapping.items():
            if key in humor_style.lower():
                style_scores[value] += 2
                break
    
    # 9. Consider the template if available
    template_style_mapping = {
        "distracted boyfriend": "relatable",
        "drake": "relatable",
        "expanding brain": "absurdist",
        "galaxy brain": "absurdist",
        "this is fine": "nihilistic",
        "disaster girl": "dark",
        "stonks": "absurdist",
        "chad": "relatable"
    }
    
    if template and template in template_style_mapping:
        template_style = template_style_mapping[template]
        style_scores[template_style] += 2
    
    # 10. Use the analysis text if available for additional signals
    if analysis:
        analysis_lower = analysis.lower()
        
        # Look for strong indicators in the model's analysis
        if "technical" in analysis_lower or "programming" in analysis_lower or "code" in analysis_lower:
            style_scores["programmer"] += 2
            
        if "absurd" in analysis_lower or "surreal" in analysis_lower or "nonsensical" in analysis_lower:
            style_scores["absurdist"] += 2
            
        if "self" in analysis_lower and ("deprecat" in analysis_lower or "mock" in analysis_lower):
            style_scores["self_deprecating"] += 2
            
        if "nihilis" in analysis_lower or "existential" in analysis_lower or "meaningless" in analysis_lower:
            style_scores["nihilistic"] += 2
            
        if "dark" in analysis_lower or "morbid" in analysis_lower or "taboo" in analysis_lower:
            style_scores["dark"] += 2
            
        if "relatable" in analysis_lower or "everyday" in analysis_lower or "common experience" in analysis_lower:
            style_scores["relatable"] += 2
    
    # Find the style with the highest score
    selected_style = max(style_scores.items(), key=lambda x: x[1])[0]
    
    # Log the reasoning
    reasoning = f"Style scores: {style_scores} → Selected: {selected_style}"
    print(f"Chain-of-thought: {reasoning}")
    
    return selected_style

def extract_context(caption, template=None):
    """
    Extract context information from the caption to enhance the prompt
    """
    # Initialize context
    context = {}
    
    # Detect possible subjects
    subject_patterns = [
        (r"when (my|your|the|a) (\w+)", "subject"),
        (r"me (when|after|before)", "user"),
        (r"(people|everyone|nobody|somebody) (who|when)", "people")
    ]
    
    for pattern, subject_type in subject_patterns:
        match = re.search(pattern, caption.lower())
        if match:
            if subject_type == "subject" and match.group(2):
                context["subject"] = match.group(2)
            else:
                context["subject"] = subject_type
    
    # Detect setting
    settings = {
        "work": ["office", "work", "job", "boss", "coworker", "meeting", "career", "workplace"],
        "school": ["school", "class", "teacher", "student", "homework", "exam", "grades", "study"],
        "home": ["home", "house", "living room", "bedroom", "kitchen", "family", "roommate"],
        "online": ["internet", "online", "website", "social media", "zoom", "wifi", "browser"],
        "tech": ["computer", "device", "phone", "laptop", "gaming", "technology"],
        "social": ["party", "date", "friends", "relationship", "conversation", "social"]
    }
    
    for setting, keywords in settings.items():
        if any(keyword in caption.lower() for keyword in keywords):
            context["setting"] = setting
            break
    
    # Detect emotion
    emotions = {
        "frustration": ["frustrated", "annoying", "irritating", "can't believe", "why does"],
        "joy": ["happy", "best feeling", "exciting", "perfect", "love it when"],
        "confusion": ["confused", "what is", "how does", "don't understand", "why would"],
        "anxiety": ["anxiety", "stress", "worried", "panic", "nervous"],
        "disappointment": ["disappointed", "expected", "letdown", "failed", "mess up"]
    }
    
    for emotion, keywords in emotions.items():
        if any(keyword in caption.lower() for keyword in keywords):
            context["emotion"] = emotion
            break
    
    # Use template information to enhance context
    if template:
        template_contexts = {
            "drake": {"format": "comparison", "structure": "rejection vs. preference"},
            "expanding brain": {"format": "progression", "structure": "increasing absurdity"},
            "distracted boyfriend": {"format": "distraction", "structure": "being tempted"},
            "woman yelling at cat": {"format": "argument", "structure": "conflict between perspectives"},
            "two buttons": {"format": "dilemma", "structure": "difficult choice"},
            "always has been": {"format": "revelation", "structure": "surprising truth"}
        }
        
        if template in template_contexts:
            context.update(template_contexts[template])
    
    return context

def generate_flux_guidance(style):
    """
    Generate specific visual guidance for Flux image generation
    based on the selected style
    """
    if style not in IMAGE_STYLES:
        style = "relatable"  # Fallback to most neutral style
    
    style_data = IMAGE_STYLES[style]
    
    # Select random elements from each category for variety
    visual_tone = random.choice(style_data["visual_tone"])
    composition = random.choice(style_data["composition"])
    lighting = random.choice(style_data["lighting"])
    
    # Combine into guidance
    guidance = f"""
Visual style guidance:
- Tone: {visual_tone}
- Composition: {composition}
- Lighting: {lighting}"""
    
    return guidance

def extract_expressions(caption):
    """
    Extract likely character expressions from the caption
    """
    caption_lower = caption.lower()
    expressions = []
    
    for pattern, expression in EXPRESSION_PATTERNS.items():
        if re.search(pattern, caption_lower):
            expressions.append(expression)
    
    if expressions:
        return "\n\nCharacter expressions: " + "; ".join(expressions[:2])
    
    return ""

def create_enhanced_prompt(caption, template, humor_style, style, context=None):
    """
    Create a rich, context-aware prompt for the model
    """
    # Start with the instruction style
    instruction = INSTRUCTION_STYLES[style]
    
    # Build the prompt parts
    prompt_parts = [instruction]
    
    # Add caption
    prompt_parts.append(f"Caption: {caption}")
    
    # Add template if available
    if template:
        prompt_parts.append(f"Template: {template}")
    
    # Add humor style
    prompt_parts.append(f"Humor Style: {humor_style}")
    
    # Add context if available
    if context:
        for key, value in context.items():
            prompt_parts.append(f"{key.capitalize()}: {value}")
    
    # Add Flux-specific guidance
    flux_guidance = generate_flux_guidance(style)
    prompt_parts.append(flux_guidance)
    
    # Add final instruction for detailed visual description
    prompt_parts.append("""
Now, describe the scene in vivid detail, focusing on visual elements that would make a compelling image. 
Include details about:
- Character expressions and body language
- Setting and environment
- Lighting and color palette
- Composition and framing
- Any text or captions that should appear in the image

Description:""")
    
    # Combine all parts with newlines
    return "\n\n".join(prompt_parts)

def tune_generation_parameters(style, creative_mode=False):
    """Optimize generation parameters based on style"""
    # Base parameters - less creative by default (closer to training data)
    if creative_mode:
        # More creative/diverse outputs
        params = {
            "max_length": 512,
            "temperature": 0.7,
            "top_p": 0.9,
            "do_sample": True,
            "repetition_penalty": 1.1
        }
        
        # Style-specific adjustments for creative mode
        style_params = {
            "nihilistic": {"temperature": 0.75, "top_p": 0.85},  # Slightly higher for more cynical takes
            "absurdist": {"temperature": 0.85, "top_p": 0.92},   # Higher for more random and creative outputs
            "relatable": {"temperature": 0.65, "top_p": 0.85},   # Lower for more consistent output
            "self_deprecating": {"temperature": 0.7, "top_p": 0.87},
            "programmer": {"temperature": 0.6, "top_p": 0.85},   # Lower for more technical precision
            "dark": {"temperature": 0.75, "top_p": 0.88}         # Balanced for dark humor
        }
    else:
        # Training-like outputs (less diverse, more consistent with training data)
        params = {
            "max_length": 512,
            "temperature": 0.5,  # Lower temperature for more deterministic outputs
            "top_p": 0.82,       # Lower top_p for less diversity
            "do_sample": True,
            "repetition_penalty": 1.2,  # Higher repetition penalty
            "top_k": 40          # Add top_k to further constrain generation
        }
        
        # Style-specific adjustments for training-like mode
        style_params = {
            "nihilistic": {"temperature": 0.55, "top_p": 0.8},
            "absurdist": {"temperature": 0.6, "top_p": 0.85},
            "relatable": {"temperature": 0.45, "top_p": 0.78},
            "self_deprecating": {"temperature": 0.5, "top_p": 0.8},
            "programmer": {"temperature": 0.4, "top_p": 0.75},
            "dark": {"temperature": 0.55, "top_p": 0.82}
        }
    
    # Update with style-specific parameters
    if style in style_params:
        params.update(style_params[style])
        
    return params

def post_process_description(description):
    """
    Clean and enhance the description for optimal Flux compatibility
    """
    # Remove any repeated sentences
    lines = description.split("\n")
    unique_lines = []
    seen_content = set()
    
    for line in lines:
        # Normalize the line to check for near-duplicates
        normalized = re.sub(r'\s+', ' ', line.lower().strip())
        if normalized and normalized not in seen_content and len(normalized) > 5:
            seen_content.add(normalized)
            unique_lines.append(line)
    
    # Join the unique lines back together
    description = "\n".join(unique_lines)
    
    # Remove excessive whitespace
    description = re.sub(r'\n{3,}', '\n\n', description)
    
    # Ensure consistent formatting
    if not description.strip().endswith(('.', '!', '?')):
        description = description.strip() + '.'
        
    # Look for any remaining instruction text that might have leaked through
    instructions = ["describe the scene", "your description should", "focus on", "include details"]
    for instruction in instructions:
        if instruction in description.lower():
            # Try to remove just that sentence
            sentences = re.split(r'(?<=[.!?])\s+', description)
            cleaned_sentences = [s for s in sentences if instruction not in s.lower()]
            description = " ".join(cleaned_sentences)
    
    return description

def batch_mode(model, tokenizer, output_dir, batch_size=8, max_length=512, style=None, generate_images=False):
    """
    Run in batch mode, generating multiple descriptions interactively
    
    Args:
        model: The loaded language model
        tokenizer: The tokenizer for the model
        output_dir: Directory to save outputs
        batch_size: Number of descriptions to generate in a batch
        max_length: Maximum token length for generated descriptions
        style: Image style to use for generation
        generate_images: Whether to also generate images from descriptions
    """
    print(f"Running in interactive batch mode. Press Ctrl+C to exit.")
    print(f"Outputs will be saved to: {output_dir}")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize Flux pipeline if we need to generate images
    flux_pipeline = None
    if generate_images:
        print("Initializing Flux image generation pipeline")
        try:
            # Try to load with fine-tuned model first
            if os.path.exists(FLUX_FINETUNED_MODEL_PATH) and os.listdir(FLUX_FINETUNED_MODEL_PATH):
                print(f"Loading Flux with fine-tuned model from {FLUX_FINETUNED_MODEL_PATH}")
                flux_pipeline = create_flux_pipeline(FLUX_BASE_MODEL_PATH, FLUX_FINETUNED_MODEL_PATH)
            else:
                # Otherwise just use base model
                print(f"Loading Flux base model from {FLUX_BASE_MODEL_PATH}")
                flux_pipeline = create_flux_pipeline(FLUX_BASE_MODEL_PATH)
        except Exception as e:
            print(f"Error loading Flux pipeline: {e}")
            generate_images = False
    
    # Interactive batch processing loop
    try:
        batch_num = 1
        while True:
            print(f"\n--- Batch {batch_num} ---")
            
            # Ask for captions to process
            captions = []
            for i in range(batch_size):
                caption = input(f"Enter caption {i+1}/{batch_size} (press Enter to skip, 'q' to finish): ")
                if caption.lower() in ('q', 'quit', 'exit'):
                    if i == 0 and not captions:
                        return  # Exit if no captions entered
                    break
                if caption:  # Only add non-empty captions
                    captions.append(caption)
            
            if not captions:
                print("No captions entered. Exiting batch mode.")
                break
            
            print(f"Processing {len(captions)} captions...")
            
            # Process each caption
            for i, caption in enumerate(captions):
                try:
                    print(f"\nProcessing caption {i+1}/{len(captions)}: {caption}")
                    
                    # Detect the meme template
                    template = detect_template(caption)
                    if template:
                        print(f"Detected template: {template}")
                    else:
                        print("No specific template detected")
                    
                    # Generate the description
                    description, detected_style = generate_enhanced_description(
                        model=model, 
                        tokenizer=tokenizer, 
                        caption=caption,
                        template=template,
                        creative_mode=True
                    )
                    
                    # Create a timestamp for the filename
                    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    
                    # Save the description to a file
                    output_path = os.path.join(output_dir, f"description_{timestamp}.txt")
                    with open(output_path, "w") as f:
                        f.write(f"Caption: {caption}\n\n")
                        if template:
                            f.write(f"Template: {template}\n")
                        f.write(f"Style: {detected_style}\n\n")
                        f.write(description)
                    
                    print(f"✅ Description saved to {output_path}")
                    
                    # Generate an image if requested
                    if generate_images and flux_pipeline:
                        try:
                            image_path = generate_flux_image(
                                pipeline=flux_pipeline,
                                prompt=description,
                                output_dir=output_dir
                            )
                            if image_path:
                                print(f"✅ Image generated and saved to {image_path}")
                        except Exception as e:
                            print(f"❌ Error generating image: {e}")
                
                except Exception as e:
                    print(f"❌ Error processing caption: {e}")
            
            batch_num += 1
            
            # Ask if user wants to continue with another batch
            continue_input = input("\nProcess another batch? (y/n): ")
            if continue_input.lower() not in ('y', 'yes'):
                print("Exiting batch mode.")
                break
    
    except KeyboardInterrupt:
        print("\nBatch mode interrupted. Exiting.")
    
    print(f"\nBatch processing complete. All outputs saved to {output_dir}")

def generate_enhanced_description(model, tokenizer, caption, template=None, humor_style=None, creative_mode=False):
    """
    Generate an enhanced description optimized for Flux image generation
    """
    # Step 1: If humor_style not provided, determine it with enhanced analysis
    if not humor_style:
        print("Determining humor style with enhanced analysis...")
        humor_style, analysis = classify_humor(model, tokenizer, caption, template)
        print(f"Detected humor style: {humor_style}")
        print(f"Analysis: {analysis[:100]}..." if len(analysis) > 100 else f"Analysis: {analysis}")
    else:
        analysis = None
    
    # Step 2: Determine the appropriate instruction style with improved reasoning
    style = select_instruction_style(caption, template, humor_style, analysis)
    print(f"Selected instruction style: {style}")
    
    # Step 3: Extract additional context from the caption
    context = extract_context(caption, template)
    if context:
        context_str = ", ".join(f"{k}: {v}" for k, v in context.items())
        print(f"Extracted context: {context_str}")
    
    # Step 4: Create enhanced, context-aware prompt
    prompt = create_enhanced_prompt(caption, template, humor_style, style, context)
    
    # Step 5: Tune generation parameters based on style and creativity mode
    gen_params = tune_generation_parameters(style, creative_mode=creative_mode)
    print(f"Using generation parameters: temp={gen_params['temperature']}, top_p={gen_params['top_p']}, creative_mode={creative_mode}")
    
    # Step 6: Tokenize input
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    # Step 7: Generate with optimized parameters
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=gen_params["max_length"],
            temperature=gen_params["temperature"],
            top_p=gen_params["top_p"],
            do_sample=gen_params["do_sample"],
            **{k: v for k, v in gen_params.items() if k not in ["max_length", "temperature", "top_p", "do_sample"]}
        )
    
    # Step 8: Decode and extract the generated description
    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    raw_description = full_output[len(prompt):].strip()
    
    # Step 9: Add expression guidance based on caption analysis
    expressions = extract_expressions(caption)
    if expressions:
        raw_description += expressions
    
    # Step 10: Post-process to clean up and optimize for Flux
    description = post_process_description(raw_description)
    
    return description, style

def create_flux_pipeline(base_model_path, lora_path=None):
    """
    Create a Flux pipeline for image generation
    
    Args:
        base_model_path: Path to the base Flux model
        lora_path: Optional path to LoRA weights for Flux
        
    Returns:
        FluxPipeline object
    """
    # Verify the base model path exists
    if not os.path.exists(base_model_path):
        raise FileNotFoundError(f"Flux base model not found at {base_model_path}")
    
    print(f"Creating Flux pipeline with base model at {base_model_path}")
    
    # Load the scheduler
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        base_model_path, subfolder="scheduler"
    )
    
    # Load CLIP models
    clip_model_path = os.path.join(BASE_MODEL_DIR, "clip-vit-large-patch14")
    
    if os.path.exists(clip_model_path) and os.listdir(clip_model_path):
        # Use local CLIP models if available
        print(f"Loading CLIP models from local directory: {clip_model_path}")
        try:
            # Try to load local text encoder
            clip_text_encoder = CLIPTextModel.from_pretrained(
                clip_model_path
            )
            clip_tokenizer = CLIPTokenizer.from_pretrained(
                clip_model_path
            )
            print("✅ Successfully loaded CLIP models from local directory")
        except Exception as e:
            print(f"Error loading CLIP models from local directory: {e}")
            print("Falling back to loading from Hugging Face Hub")
            # Fall back to loading from Hugging Face Hub
            clip_text_encoder = CLIPTextModel.from_pretrained(
                "openai/clip-vit-large-patch14"
            )
            clip_tokenizer = CLIPTokenizer.from_pretrained(
                "openai/clip-vit-large-patch14"
            )
    else:
        # Load from Hugging Face Hub
        print("Loading CLIP models from Hugging Face Hub")
        clip_text_encoder = CLIPTextModel.from_pretrained(
            "openai/clip-vit-large-patch14"
        )
        clip_tokenizer = CLIPTokenizer.from_pretrained(
            "openai/clip-vit-large-patch14"
        )
        
        # If we're using a custom model directory, save the models locally for future use
        if BASE_MODEL_DIR != "/Data/amine.chraibi/models":
            try:
                print(f"Saving CLIP models to {clip_model_path} for future use")
                os.makedirs(clip_model_path, exist_ok=True)
                clip_text_encoder.save_pretrained(clip_model_path)
                clip_tokenizer.save_pretrained(clip_model_path)
                print("✅ CLIP models saved successfully")
            except Exception as e:
                print(f"Warning: Failed to save CLIP models locally: {e}")
    
    # Load other model components
    try:
        print("Loading T5 text encoder from base model")
        t5_text_encoder = T5EncoderModel.from_pretrained(
            base_model_path, subfolder="text_encoder_2"
        )
        t5_tokenizer = T5TokenizerFast.from_pretrained(
            base_model_path, subfolder="tokenizer_2"
        )
    except Exception as e:
        print(f"Error loading T5 components with subfolder specified: {e}")
        print("Trying alternative folder structure...")
        t5_text_encoder = T5EncoderModel.from_pretrained(
            base_model_path, subfolder="text_encoder"
        )
        t5_tokenizer = T5TokenizerFast.from_pretrained(
            base_model_path, subfolder="tokenizer"
        )
    
    transformer = FluxTransformer2DModel.from_pretrained(
        base_model_path, subfolder="transformer"
    )
    vae = AutoencoderKL.from_pretrained(
        base_model_path, subfolder="vae"
    )
    
    # Create the pipeline
    print("Creating FluxPipeline with all components")
    pipeline = FluxPipeline(
        transformer=transformer,
        vae=vae,
        clip_text_encoder=clip_text_encoder,
        clip_tokenizer=clip_tokenizer,
        t5_text_encoder=t5_text_encoder,
        t5_tokenizer=t5_tokenizer,
        scheduler=scheduler,
    ).to("cuda")
    
    # Try to apply quantization if optimum-quanto is available
    try:
        print("Applying quantization to reduce memory usage")
        # Check if we have optimum.quanto with qfloat8 mode
        pipeline = quantize(pipeline)
        print("✅ Quantization applied successfully")
    except Exception as e:
        print(f"Warning: Couldn't apply quantization: {e}")
        print("Continuing without quantization")
    
    return pipeline

def generate_flux_image(pipeline, prompt, output_dir=FLUX_OUTPUT_DIR, height=1024, width=1024, filename=None):
    """
    Generate an image using the Flux pipeline
    
    Args:
        pipeline: The Flux pipeline to use
        prompt: The text prompt to generate from
        output_dir: Directory to save the generated image
        height: Image height
        width: Image width
        filename: Optional specific filename to use
        
    Returns:
        Path to the generated image
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate filename if not provided
    if filename is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"flux_image_{timestamp}.png"
    
    try:
        # Validate inputs
        if pipeline is None:
            raise ValueError("Pipeline is None. Make sure the FLUX model was properly loaded.")
        
        if not prompt or not isinstance(prompt, str):
            raise ValueError(f"Invalid prompt: {prompt}. Must be a non-empty string.")
        
        # Generate the image
        print(f"Generating image with prompt length: {len(prompt)} characters...")
        print(f"First 100 chars of prompt: {prompt[:100]}...")
        
        # Set reasonable defaults for generation parameters
        guidance_scale = 8.0
        num_steps = 50
        negative_prompt = "low quality, bad quality, sketches, blurry"
        
        print(f"Generation parameters: {height}x{width}, {num_steps} steps, guidance scale {guidance_scale}")
        
        image = pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale
        ).images[0]
        
        # Save the image
        image_path = os.path.join(output_dir, filename)
        image.save(image_path)
        print(f"✅ Image saved to {image_path}")
        
        return image_path
    except Exception as e:
        error_msg = str(e)
        print(f"❌ Error generating image: {error_msg}")
        
        # Log additional troubleshooting information for specific errors
        if "out of memory" in error_msg.lower():
            print("Suggestion: Try reducing the image dimensions or number of inference steps.")
        elif "not a string" in error_msg.lower():
            print(f"Prompt type: {type(prompt)}")
            print("Suggestion: Ensure the prompt is a valid string.")
        elif "cuda" in error_msg.lower():
            print("Suggestion: Check GPU availability and CUDA installation.")
        
        return None

def process_images_directory(images_dir, model, tokenizer, output_dir, max_length=512, style=None, generate_images=False):
    """
    Process a directory of images and generate descriptions for each
    
    Args:
        images_dir: Directory containing images to process
        model: The loaded language model
        tokenizer: The tokenizer for the model
        output_dir: Directory to save outputs
        max_length: Maximum token length for generated descriptions
        style: Image style to use for generation
        generate_images: Whether to also generate new images from descriptions
    """
    print(f"Processing images from directory: {images_dir}")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize Flux pipeline if we need to generate images
    flux_pipeline = None
    if generate_images:
        print("Initializing Flux image generation pipeline")
        try:
            # Try to load with fine-tuned model first
            if os.path.exists(FLUX_FINETUNED_MODEL_PATH) and os.listdir(FLUX_FINETUNED_MODEL_PATH):
                print(f"Loading Flux with fine-tuned model from {FLUX_FINETUNED_MODEL_PATH}")
                flux_pipeline = create_flux_pipeline(FLUX_BASE_MODEL_PATH, FLUX_FINETUNED_MODEL_PATH)
            else:
                # Otherwise just use base model
                print(f"Loading Flux base model from {FLUX_BASE_MODEL_PATH}")
                flux_pipeline = create_flux_pipeline(FLUX_BASE_MODEL_PATH)
        except Exception as e:
            print(f"Error loading Flux pipeline: {e}")
            generate_images = False
    
    # Get a list of image files
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp']:
        image_files.extend(glob.glob(os.path.join(images_dir, ext)))
        image_files.extend(glob.glob(os.path.join(images_dir, ext.upper())))
    
    if not image_files:
        print(f"No image files found in {images_dir}")
        return
    
    print(f"Found {len(image_files)} images to process")
    
    # Process each image
    for i, image_file in enumerate(image_files):
        print(f"\nProcessing image {i+1}/{len(image_files)}: {os.path.basename(image_file)}")
        
        try:
            # Generate a description for the image
            # (In a real implementation, this would analyze the image)
            # For this example, we just generate a random description
            
            if style:
                # Use specified style
                if style not in IMAGE_STYLES:
                    print(f"Warning: Style '{style}' not found. Using default style.")
                    style_prompt = None
                else:
                    style_prompt = IMAGE_STYLES[style]
            else:
                # Pick a random style
                style = random.choice(list(IMAGE_STYLES.keys()))
                style_prompt = IMAGE_STYLES[style]
            
            # Generate the description with or without style
            if style_prompt:
                description = generate_description(
                    model=model, 
                    tokenizer=tokenizer, 
                    style=style,
                    max_length=max_length
                )
            else:
                description = generate_description(
                    model=model, 
                    tokenizer=tokenizer, 
                    max_length=max_length
                )
            
            # Save the description to a file with same name as image
            base_name = os.path.splitext(os.path.basename(image_file))[0]
            output_path = os.path.join(output_dir, f"{base_name}_description.txt")
            with open(output_path, "w") as f:
                f.write(description)
            
            print(f"✅ Description saved to {output_path}")
            
            # Generate a new image based on the description if requested
            if generate_images and flux_pipeline:
                try:
                    print(f"Generating new image based on description")
                    new_image = flux_pipeline(
                        prompt=description,
                        negative_prompt="low quality, bad quality, sketches",
                        num_inference_steps=50,
                        guidance_scale=8.0
                    ).images[0]
                    
                    # Save the generated image
                    new_image_path = os.path.join(output_dir, f"{base_name}_generated.png")
                    new_image.save(new_image_path)
                    print(f"✅ Generated image saved to {new_image_path}")
                except Exception as e:
                    print(f"❌ Error generating image: {e}")
            
        except Exception as e:
            print(f"❌ Error processing image {image_file}: {e}")
    
    print(f"\nImage processing complete. Processed {len(image_files)} images.")
    print(f"Outputs saved to {output_dir}")
    
def generate_description(model, tokenizer, style=None, max_length=512):
    """
    Generate a meme description with the given model and tokenizer
    
    Args:
        model: The model to generate with
        tokenizer: The tokenizer to use
        style: Optional style to use for generation
        max_length: Maximum token length for generation
    
    Returns:
        Generated description text
    """
    # Define the prompt for the model
    if style:
        # Look up the style in our dictionary
        if style in IMAGE_STYLES:
            style_prompt = IMAGE_STYLES[style]
            prefix = f"Generate a meme description in the style of {style}:\n"
        else:
            # Default if style not found
            style_prompt = ""
            prefix = "Generate a meme description:\n"
    else:
        style_prompt = ""
        prefix = "Generate a meme description:\n"
    
    # Combine the prefix and style prompt
    prompt = prefix
    if style_prompt:
        prompt += f"Style: {style_prompt}\n"
    
    # Format the prompt for the model's expected format
    formatted_prompt = f"""<s>[INST] {prompt} [/INST]"""
    
    # Tokenize the prompt
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
    
    # Generate the output
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    # Decode the output
    output_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract just the generated part, not the prompt
    generated_text = output_text.split("[/INST]")[1].strip()
    
    return generated_text

def caption_to_image_pipeline(model, tokenizer, flux_pipeline, caption, output_dir=None, creative_mode=True):
    """
    Complete pipeline: caption → description → image generation
    
    Args:
        model: LLM model for description generation
        tokenizer: Tokenizer for LLM
        flux_pipeline: Initialized Flux pipeline for image generation
        caption: User input caption for the meme
        output_dir: Directory to save outputs (descriptions and images)
        creative_mode: Whether to use creative mode for description generation
        
    Returns:
        Tuple of (description_path, image_path)
    """
    if output_dir is None:
        output_dir = FLUX_OUTPUT_DIR
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Create a timestamp for the filenames
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_filename = f"meme_{timestamp}"
    
    try:
        print(f"Processing caption: {caption}")
        
        # Step 1: Detect the meme template
        template = detect_template(caption)
        if template:
            print(f"Detected template: {template}")
        else:
            print("No specific template detected")
        
        # Step 2: Generate the description
        description, detected_style = generate_enhanced_description(
            model=model, 
            tokenizer=tokenizer, 
            caption=caption,
            template=template,
            creative_mode=creative_mode
        )
        
        # Verify we got a valid description
        if not description or not isinstance(description, str) or len(description.strip()) < 10:
            print("❌ Warning: Generated description is too short or invalid")
            if description:
                print(f"Description (length {len(description)}): {description[:100]}...")
            description = f"A meme based on the caption: {caption}. In style: {detected_style}."
            print(f"Using fallback description: {description}")
        else:
            print(f"Generated description with style: {detected_style} (length: {len(description)} chars)")
        
        # Step 3: Save the description to a file
        description_path = os.path.join(output_dir, f"{base_filename}.txt")
        with open(description_path, "w") as f:
            f.write(f"Caption: {caption}\n\n")
            if template:
                f.write(f"Template: {template}\n")
            f.write(f"Style: {detected_style}\n\n")
            f.write(description)
        
        print(f"✅ Description saved to {description_path}")
        
        # Step 4: Generate the image
        image_path = None
        if flux_pipeline:
            try:
                print("Generating image from description...")
                image_path = generate_flux_image(
                    pipeline=flux_pipeline,
                    prompt=description,
                    output_dir=output_dir,
                    filename=f"{base_filename}.png"
                )
                
                if image_path:
                    print(f"✅ Image generated and saved to {image_path}")
                else:
                    print("❌ Image generation failed")
            except Exception as e:
                print(f"❌ Error generating image: {str(e)}")
        else:
            print("⚠️ Flux pipeline not initialized, skipping image generation")
        
        return description_path, image_path
        
    except Exception as e:
        print(f"❌ Error in caption-to-image pipeline: {str(e)}")
        # Try to create a minimal description and image anyway
        try:
            fallback_description = f"A meme based on the caption: {caption}"
            fallback_path = os.path.join(output_dir, f"{base_filename}_fallback.txt")
            with open(fallback_path, "w") as f:
                f.write(f"Caption: {caption}\n\n")
                f.write(fallback_description)
            print(f"✅ Fallback description saved to {fallback_path}")
            
            # Try to generate an image with the fallback description
            image_path = None
            if flux_pipeline:
                try:
                    image_path = generate_flux_image(
                        pipeline=flux_pipeline,
                        prompt=fallback_description,
                        output_dir=output_dir,
                        filename=f"{base_filename}_fallback.png"
                    )
                    if image_path:
                        print(f"✅ Fallback image generated and saved to {image_path}")
                except Exception as image_error:
                    print(f"❌ Could not generate fallback image: {str(image_error)}")
            
            return fallback_path, image_path
        except Exception as fallback_error:
            print(f"❌ Even fallback processing failed: {str(fallback_error)}")
            return None, None

def caption_to_image_interactive_mode(model, tokenizer, output_dir):
    """
    Interactive mode for the caption-to-image pipeline
    
    Args:
        model: LLM model for description generation
        tokenizer: Tokenizer for LLM
        output_dir: Directory to save outputs
    """
    print("\n=== Caption to Image Interactive Mode ===")
    print("Initializing models...")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize Flux pipeline
    flux_pipeline = None
    try:
        print("Initializing Flux image generation pipeline...")
        
        # First check that the model path actually exists
        if not os.path.exists(FLUX_BASE_MODEL_PATH):
            print(f"⚠️ FLUX base model not found at {FLUX_BASE_MODEL_PATH}")
            print("You need to download the model first using --force_download")
            print("Continuing in description-only mode")
        else:
            # Check for fine-tuned model
            has_finetuned = (os.path.exists(FLUX_FINETUNED_MODEL_PATH) and 
                            os.listdir(FLUX_FINETUNED_MODEL_PATH))
            
            if has_finetuned:
                print(f"Loading Flux with fine-tuned model from {FLUX_FINETUNED_MODEL_PATH}")
                flux_pipeline = create_flux_pipeline(FLUX_BASE_MODEL_PATH, FLUX_FINETUNED_MODEL_PATH)
            else:
                print(f"Loading Flux base model from {FLUX_BASE_MODEL_PATH}")
                flux_pipeline = create_flux_pipeline(FLUX_BASE_MODEL_PATH)
                
            print("✅ Flux pipeline initialized successfully")
    except Exception as e:
        print(f"❌ Error initializing Flux pipeline: {str(e)}")
        print("Continuing in description-only mode")
    
    # Now that all models are initialized, display the user instructions
    print("\n=== Ready for Captions ===")
    print("Enter meme captions to generate descriptions and images")
    print("The images will be generated using the FLUX model")
    print(f"Outputs will be saved to: {output_dir}")
    print("Type 'quit' to exit\n")
    
    # Interactive loop - only runs after all models are initialized
    while True:
        # Get user input
        caption = input("\nEnter a meme caption (or 'quit' to exit): ")
        
        # Check if user wants to quit
        if caption.lower() in ['quit', 'exit', 'q']:
            print("Exiting interactive mode. Goodbye!")
            break
        
        # Skip empty inputs
        if not caption.strip():
            print("Please enter a valid caption.")
            continue
        
        # Run the pipeline
        try:
            description_path, image_path = caption_to_image_pipeline(
                model=model,
                tokenizer=tokenizer,
                flux_pipeline=flux_pipeline,
                caption=caption,
                output_dir=output_dir,
                creative_mode=True
            )
            
            if description_path and not image_path and flux_pipeline is None:
                print("\nNote: Images weren't generated because the Flux model couldn't be loaded.")
                print("Try downloading the model with: python 5_generate_descriptions.py --force_download --models_dir /Data/amine.chraibi/models")
            
        except Exception as e:
            print(f"❌ Error processing caption: {str(e)}")
        
        # Ask if user wants to continue
        continue_input = input("\nGenerate another image? (y/n): ")
        if continue_input.lower() not in ['y', 'yes']:
            print("Exiting interactive mode. Goodbye!")
            break
    
    print(f"\nInteractive session complete. All outputs saved to {output_dir}")

def main():
    global MODEL_PATH, BASE_MODEL_DIR, FLUX_BASE_MODEL_PATH, FLUX_FINETUNED_MODEL_PATH
    
    # Parse arguments
    parser = argparse.ArgumentParser(description="Generate meme descriptions with a fine-tuned model")
    parser.add_argument("--model", type=str, default=MODEL_PATH, help="Path to the fine-tuned model")
    parser.add_argument("--output", type=str, default="descriptions", help="Output directory for descriptions")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for description generation")
    parser.add_argument("--max_length", type=int, default=512, help="Maximum sequence length")
    parser.add_argument("--base_model", action="store_true", help="Use base model instead of fine-tuned model")
    parser.add_argument("--images", type=str, default=None, help="Directory containing image files to process")
    parser.add_argument("--style", type=str, default=None, help=f"Image style to use (options: {', '.join(IMAGE_STYLES.keys())})")
    parser.add_argument("--generate_images", action="store_true", help="Generate images based on descriptions")
    parser.add_argument("--skip_model_check", action="store_true", help="Skip model existence checks")
    parser.add_argument("--force_download", action="store_true", help="Force download of models even if they exist locally")
    parser.add_argument("--models_dir", type=str, default=BASE_MODEL_DIR, help="Directory to store/load models from")
    parser.add_argument("--interactive", action="store_true", help="Run in caption-to-image interactive mode")
    args = parser.parse_args()
    
    # Update paths based on models_dir if specified
    if args.models_dir != BASE_MODEL_DIR:
        print(f"Changing models directory from default {BASE_MODEL_DIR} to: {args.models_dir}")
        BASE_MODEL_DIR = args.models_dir
        
        # Update Flux model paths
        FLUX_BASE_MODEL_PATH = os.path.join(BASE_MODEL_DIR, "FLUX.1-dev")
        FLUX_FINETUNED_MODEL_PATH = os.path.join(BASE_MODEL_DIR, "simpletuner-lora-meme")
        
        # Override model path if it's the default one
        if args.model == MODEL_PATH:
            MODEL_PATH = os.path.join(BASE_MODEL_DIR, os.path.basename(MODEL_PATH))
            args.model = MODEL_PATH
            print(f"Updated model path to: {MODEL_PATH}")
    else:
        print(f"Using default models directory: {BASE_MODEL_DIR}")
    
    # IMPORTANT: All models will be saved to this directory (including Mistral)
    print(f"⚠️ IMPORTANT: All models will be downloaded to: {BASE_MODEL_DIR} ⚠️")
    print(f"  - Mistral model will be at: {os.path.join(BASE_MODEL_DIR, 'Mistral-7B-Instruct-v0.2')}")
    print(f"  - FLUX model will be at: {FLUX_BASE_MODEL_PATH}")
    print(f"  - CLIP model will be at: {os.path.join(BASE_MODEL_DIR, 'clip-vit-large-patch14')}")
    
    print("\n=== Starting Model Initialization ===")
    
    if not args.skip_model_check:
        # Ensure all models are downloaded
        print("Checking and downloading required models...")
        ensure_models_exist(base_model_dir=BASE_MODEL_DIR, force_download=args.force_download)
    
    # Create the output directory if it doesn't exist
    os.makedirs(args.output, exist_ok=True)
    
    # Load the model
    print("\nLoading language model...")
    model, tokenizer = load_model(
        model_path=args.model, 
        use_base_model=args.base_model,
        use_base_dir=BASE_MODEL_DIR
    )
    
    # Prepare the model for generation
    model.eval()
    print("Models loaded and ready for use.")
    
    print("\n=== Model Initialization Complete ===")
    
    # Choose the mode to run in
    if args.interactive:
        # Run in caption-to-image interactive mode
        caption_to_image_interactive_mode(model, tokenizer, args.output)
    elif args.images:
        # Process images in the specified directory
        process_images_directory(args.images, model, tokenizer, args.output, args.max_length, args.style, args.generate_images)
    else:
        # Use batch mode to generate descriptions
        batch_mode(model, tokenizer, args.output, args.batch_size, args.max_length, args.style, args.generate_images)
    
    print(f"\nProcessing complete. Outputs saved to {args.output}/")

if __name__ == "__main__":
    main()
