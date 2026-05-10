import gradio as gr
import json
import os

# --- Configuration ---
IMAGE_DIR = "/home/anchiehc/project/SpatialAgents/RVILA/runs/vis/corpus_correctness"  # Update this to your folder
SAVE_FILE = "/home/anchiehc/project/SpatialAgents/RVILA/runs/vis/corpus_correctness/annotations.json"
# Get list of images (supporting jpg, png, jpeg)
image_list = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

def load_annotations():
    if os.path.exists(SAVE_FILE):
        with open(SAVE_FILE, 'r') as f:
            return json.load(f)
    return {}

def get_resume_index(annotations):
    # Find the first image in the list that isn't in our JSON yet
    for i, img_name in enumerate(image_list):
        if img_name not in annotations:
            return i
    return len(image_list)  # All done

# Initial setup
annotations = load_annotations()
start_idx = get_resume_index(annotations)

def get_stats(current_idx):
    done = len(annotations)
    remained = len(image_list) - done
    return f"**Progress:** {done}/{len(image_list)} | **Remaining:** {remained}"

def load_image(index):
    if 0 <= index < len(image_list):
        img_name = image_list[index]
        img_path = os.path.join(IMAGE_DIR, img_name)
        # Check if already labeled, otherwise default "0"
        existing_label = annotations.get(img_name, "0")
        return img_path, f"Showing: {img_name}", existing_label, get_stats(index)
    return None, "All images annotated!", "0", get_stats(index)

def save_and_next(index, label):
    img_name = image_list[index]
    annotations[img_name] = label
    with open(SAVE_FILE, 'w') as f:
        json.dump(annotations, f, indent=4)
    
    return index + 1, *load_image(index + 1)

def skip_image(index):
    return index + 1, *load_image(index + 1)

# --- UI Setup ---
with gr.Blocks() as demo:
    gr.Markdown("# 📊 Image Annotation Tool")
    
    current_idx = gr.State(value=start_idx)
    
    with gr.Row():
        with gr.Column(scale=3):
            image_display = gr.Image(label="Current Image", type="filepath")
        with gr.Column(scale=1):
            status_tracker = gr.Markdown(get_stats(start_idx)) # Shows remained count
            info_text = gr.Markdown("Loading...")
            
            label_radio = gr.Radio(
                choices=["0", "1", "2"], 
                value="0", 
                label="Label (Incorrect Count)"
            )
            
            with gr.Row():
                skip_btn = gr.Button("Skip ⏭️")
                submit_btn = gr.Button("Submit ✅", variant="primary")

    # Load starting point (either 0 or the resumed index)
    demo.load(load_image, inputs=[current_idx], outputs=[image_display, info_text, label_radio, status_tracker])

    submit_btn.click(
        save_and_next, 
        inputs=[current_idx, label_radio], 
        outputs=[current_idx, image_display, info_text, label_radio, status_tracker]
    )

    skip_btn.click(
        skip_image,
        inputs=[current_idx],
        outputs=[current_idx, image_display, info_text, label_radio, status_tracker]
    )

if __name__ == "__main__":
    demo.launch(share=True, debug=True)