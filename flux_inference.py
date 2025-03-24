import os
import torch
from optimum.quanto import freeze, qfloat8, quantize
from diffusers import FlowMatchEulerDiscreteScheduler, AutoencoderKL
from diffusers.models.transformers.transformer_flux import FluxTransformer2DModel
from diffusers.pipelines.flux.pipeline_flux import FluxPipeline
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast
from PIL import Image
import datetime

def create_pipeline(base_model_path, finetuned_model_path=None):
    # Load base components
    dtype = torch.bfloat16
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(base_model_path, subfolder="scheduler")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14", torch_dtype=dtype)
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14", torch_dtype=dtype)
    text_encoder_2 = T5EncoderModel.from_pretrained(base_model_path, subfolder="text_encoder_2", torch_dtype=dtype)
    tokenizer_2 = T5TokenizerFast.from_pretrained(base_model_path, subfolder="tokenizer_2", torch_dtype=dtype)
    vae = AutoencoderKL.from_pretrained(base_model_path, subfolder="vae", torch_dtype=dtype)
    transformer = FluxTransformer2DModel.from_pretrained(base_model_path, subfolder="transformer", torch_dtype=dtype)
    
    # Create pipeline
    pipe = FluxPipeline(
        scheduler=scheduler,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        text_encoder_2=text_encoder_2,
        tokenizer_2=tokenizer_2,
        vae=vae,
        transformer=transformer,
    )
    
    # Load LoRA weights if provided
    if finetuned_model_path:
        pipe.load_lora_weights(finetuned_model_path)
    
    # Quantize and freeze components
    quantize(pipe.transformer, weights=qfloat8)
    freeze(pipe.transformer)
    quantize(pipe.text_encoder_2, weights=qfloat8)
    freeze(pipe.text_encoder_2)
    
    # Enable CPU offload and move to CUDA
    pipe.enable_model_cpu_offload()
    pipe.to("cuda")
    
    return pipe

def generate_image(pipe, prompt, output_dir="generated_images"):
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate the image
    print(f"Generating image for prompt: {prompt}")
    image = pipe(
        prompt, 
        height=1024, 
        width=1024, 
        num_inference_steps=15, 
        guidance_scale=7.5
    ).images[0]
    
    # Create a timestamp for the filename
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}.png"
    image_path = os.path.join(output_dir, filename)
    
    # Save the image
    image.save(image_path)
    print(f"Image saved to: {image_path}")
    
    return image_path

def main():
    # Model paths
    base_model_path = "/Data/amine.chraibi/models/FLUX.1-dev"
    finetuned_model_path = "/Data/amine.chraibi/models/simpletuner-lora-meme"
    output_dir = "generated_images"
    
    print("Loading FLUX model...")
    # Load the model (using finetuned model if available)
    pipe = create_pipeline(base_model_path, finetuned_model_path)
    print("Model loaded successfully!")
    
    # Interactive loop
    while True:
        # Get user input
        prompt = input("\nEnter an image description (or 'quit' to exit): ")
        
        # Check if user wants to quit
        if prompt.lower() in ['quit', 'exit', 'q']:
            print("Exiting program. Goodbye!")
            break
        
        # Skip empty inputs
        if not prompt.strip():
            print("Please enter a valid description.")
            continue
        
        try:
            # Generate the image
            image_path = generate_image(pipe, prompt, output_dir)
            print(f"✅ Image generated successfully!")
        except Exception as e:
            print(f"❌ Error generating image: {e}")

if __name__ == "__main__":
    main() 