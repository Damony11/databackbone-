import runpod
import torch
import base64
import gc
from io import BytesIO
from PIL import Image
from diffusers import (
    FluxPipeline,
    FluxImg2ImgPipeline,
    BitsAndBytesConfig
)
from huggingface_hub import login

# === SECURITY ===
# It is recommended to use the HF_TOKEN environment variable in RunPod settings
login(token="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")

# --- GLOBAL CONFIG ---
device = "cuda"
base_pipe = None

# 4-bit config to squeeze FLUX into smaller, cheaper GPUs
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

def get_pipe():
    """Loads FLUX weights once and keeps them in VRAM"""
    global base_pipe
    if base_pipe is None:
        print("🚀 Loading FLUX.1 [schnell]...")
        base_pipe = FluxPipeline.from_pretrained(
            "black-forest-labs/FLUX.1-schnell",
            quantization_config=quant_config,
            torch_dtype=torch.bfloat16
        )
        base_pipe.enable_model_cpu_offload()
    return base_pipe

# --- MAIN HANDLER ---
def handler(job):
    job_input = job['input']
    mode = job_input.get("mode", "text-to-image").lower()
    prompt = job_input.get("prompt", "")
    image_b64 = job_input.get("image") # Base64 string from frontend

    if not prompt:
        return {"error": "No prompt provided"}

    try:
        # Always get the base Text-to-Image pipeline first
        main_pipe = get_pipe()

        if mode == "image-to-image" and image_b64:
            # === IMAGE-TO-IMAGE (MODIFICATION) ===
            # We create an editor pipe using the weights ALREADY in memory
            pipe = FluxImg2ImgPipeline.from_pipe(main_pipe)
            init_image = Image.open(BytesIO(base64.b64decode(image_b64))).convert("RGB")
            
            result = pipe(
                prompt=prompt,
                image=init_image,
                strength=0.65, # How much to change the original (0.0 to 1.0)
                num_inference_steps=4 # Schnell only needs 4 steps
            ).images[0]
        else:
            # === TEXT-TO-IMAGE (GENERATION) ===
            result = main_pipe(
                prompt=prompt,
                num_inference_steps=4,
                guidance_scale=0.0 # Standard for Schnell
            ).images[0]

        # Convert the PIL image to Base64 for the website
        buffered = BytesIO()
        result.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
        # Return the exact HTML format your frontend expects
        html_response = f'<img src="data:image/jpeg;base64,{img_str}" style="width: 100%; border-radius: 8px;">'
        return {"response": html_response}

    except Exception as e:
        return {"error": str(e)}

runpod.serverless.start({"handler": handler})

