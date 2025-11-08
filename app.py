import streamlit as st, PyPDF2, re, torch, time, os, csv, base64
from diffusers import FluxPipeline
from google.colab import drive
drive.mount('/content/drive')

st.set_page_config(page_title="BulkFlux PDF", layout="centered")
st.title("📄➜🖼️ Bulk Image Generator")
st.markdown("*Powered by FLUX.1-schnell – totally free & unlimited*")

@st.cache_resource
def load_pipe():
    return FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell",
                                         torch_dtype=torch.bfloat16).to("cuda")
pipe = load_pipe()

uploaded = st.file_uploader("PDF upload karo (har line: number. prompt)", type=["pdf"])
if uploaded:
    reader = PyPDF2.PdfReader(uploaded)
    prompts = []
    for page in reader.pages:
        text = page.extract_text()
        for line in text.splitlines():
            m = re.match(r"(\d+)\.\s*(.+)", line.strip())
            if m:
                prompts.append((int(m.group(1)), m.group(2)))
    prompts.sort(key=lambda x: x[0])
    st.write(f"{len(prompts)} prompts loaded")

    if st.button("Generate All"):
        os.makedirs("output", exist_ok=True)
        zip_paths = []
        progress = st.progress(0)
        for idx, (num, p) in enumerate(prompts, 1):
            image = pipe(p, num_inference_steps=4, guidance_scale=0.0).images[0]
            path = f"output/{num}.png"
            image.save(path)
            zip_paths.append(path)
            progress.progress(idx / len(prompts))
        # Auto ZIP
        import zipfile
        with zipfile.ZipFile("bulk_images.zip", "w") as z:
            for p in zip_paths:
                z.write(p)
        with open("bulk_images.zip", "rb") as f:
            st.download_button("Download ZIP", f, file_name="bulk_images.zip")
