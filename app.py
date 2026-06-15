# app.py
import os
import logging

# Mute system warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
logging.getLogger("transformers").setLevel(logging.ERROR)

import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# 1. Page Config
st.set_page_config(
    page_title="Standard GPT Text Generator",
    page_icon="🔮",
    layout="wide"
)

# 2. Custom CSS (Royal Lavender & Velvet Amethyst Theme)
st.markdown("""
    <style>
        /* Warm Lavender Page Background */
        .stApp {
            background-color: #faf8ff;
            color: #2e1065;
        }
        
        /* Royal Lavender Header Card */
        .lavender-header {
            background: linear-gradient(135deg, #f5f3ff 0%, #ede9fe 100%);
            border: 1px solid #ddd6fe;
            border-radius: 16px;
            padding: 30px;
            margin-bottom: 25px;
            box-shadow: 0 4px 6px -1px rgba(109, 40, 217, 0.05);
        }
        
        .gradient-heading {
            font-size: 2.6rem;
            font-weight: 800;
            background: linear-gradient(135deg, #7c3aed 0%, #5b21b6 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
        }
        
        .title-subtitle {
            font-size: 1.05rem;
            color: #4c1d95;
            margin-top: 5px;
        }

        /* Container Overrides for Light Cards */
        div[data-testid="stVerticalBlockBorderDiv"] {
            background-color: #ffffff !important;
            border: 1px solid #ddd6fe !important;
            border-radius: 12px !important;
            padding: 24px !important;
            box-shadow: 0 4px 6px -1px rgba(109, 40, 217, 0.04) !important;
        }

        /* Fluid Column Headers */
        .col-header-left {
            color: #7c3aed; /* Amethyst */
            font-weight: 700;
            font-size: 1.3rem;
            margin-bottom: 15px;
            border-left: 5px solid #7c3aed;
            padding-left: 10px;
        }
        
        .col-header-right {
            color: #5b21b6; /* Royal Violet */
            font-weight: 700;
            font-size: 1.3rem;
            margin-bottom: 15px;
            border-left: 5px solid #5b21b6;
            padding-left: 10px;
        }

        /* Generated Output Card */
        .output-card {
            background-color: #ffffff;
            border-radius: 12px;
            padding: 25px;
            box-shadow: 0 4px 6px -1px rgba(109, 40, 217, 0.05);
            border: 1px solid #ddd6fe;
            border-top: 5px solid #7c3aed;
            color: #2e1065;
            line-height: 1.6;
            font-size: 1.05rem;
            min-height: 150px;
        }

        /* Sidebar Badge Styling */
        .sidebar-badge {
            background-color: #f5f3ff;
            color: #4c1d95;
            padding: 10px 14px;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.85rem;
            margin-bottom: 10px;
            display: inline-block;
            width: 100%;
            border: 1px solid #ddd6fe;
            border-left: 4px solid #7c3aed;
        }
    </style>
""", unsafe_allow_html=True)

# 3. Sidebar Navigation
with st.sidebar:
    st.markdown("<h2 style='color: #7c3aed; font-weight:800; margin-top:0;'>GPT Console</h2>", unsafe_allow_html=True)
    st.divider()
    st.markdown("<p style='color: #4c1d95; font-weight: 600;'>Generation Capabilities:</p>", unsafe_allow_html=True)
    st.markdown('<div class="sidebar-badge">✍️ Story Writing</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-badge">📖 Creative Hook</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-badge">💬 Sentence Completion</div>', unsafe_allow_html=True)
    st.divider()
    st.caption("Engine: Standard GPT-2 (124M params)")

# 4. Preset Prompts Mapping
PRESETS = {
    "Write custom prompt...": "",
    "Science Fiction Hook 🌌": "In the year 2088, the first quantum portal was accidentally opened inside",
    "Ancient Mystery Hook 📜": "Deep in the forgotten catacombs beneath Rome, archeologists discovered a hidden room containing",
    "Futuristic Technology Hook 🤖": "The secret to advanced artificial intelligence was finally solved when researchers combined"
}

# 5. Smart Model Loader
@st.cache_resource
def load_gpt():
    local_model_path = 'gpt_model'
    local_tokenizer_path = 'gpt_tokenizer'
    hub_model_name = "gpt2"
    
    if os.path.exists(local_model_path) and os.path.exists(local_tokenizer_path):
        tokenizer = AutoTokenizer.from_pretrained(local_tokenizer_path)
        model = AutoModelForCausalLM.from_pretrained(local_model_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(hub_model_name)
        model = AutoModelForCausalLM.from_pretrained(hub_model_name)
        
    return model, tokenizer

# Check if causal LM module exists
try:
    from transformers import AutoModelForCausalLM
    model, tokenizer = load_gpt()
except Exception as e:
    model, tokenizer = None, None

# 6. Royal Lavender Header Card
st.markdown("""
    <div class="lavender-header">
        <h1 class="gradient-heading">Standard GPT Text Generator</h1>
        <div class="title-subtitle">Generative sequence completion utilizing standard GPT-2 autoregressive transformer layers</div>
    </div>
""", unsafe_allow_html=True)

if model is None or tokenizer is None:
    st.error("🚨 **GPT initialization failed.** Unable to load the model from local paths or the Hugging Face Hub.")
else:
    # 2-Column Balanced Layout
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        with st.container(border=True):
            st.markdown('<div class="col-header-left">📥 Prompt Playground</div>', unsafe_allow_html=True)
            
            preset_choice = st.selectbox(
                "Select a preloaded creative writing baseline:",
                options=list(PRESETS.keys())
            )
            default_text = PRESETS[preset_choice] if PRESETS[preset_choice] != "" else ""
            
            user_input = st.text_area(
                "Input prompt sequence (starting text):",
                value=default_text,
                height=140,
                placeholder="Type your story prompt here..."
            )
            
            st.write("###")
            st.markdown("<h5 style='color: #4c1d95; font-weight: 600;'>Generation Parameters</h5>", unsafe_allow_html=True)
            gen_len = st.slider("Max Generated Tokens", min_value=10, max_value=80, value=35, step=5)
            temperature = st.slider("Creativity Index (Temperature)", min_value=0.2, max_value=1.5, value=0.7, step=0.1)

    with col_right:
        with st.container(border=True):
            st.markdown('<div class="col-header-right">📊 Generative Output Panel</div>', unsafe_allow_html=True)
            
            trigger_button = st.button("Generate Completion", type="primary", use_container_width=True)
            
            st.write("###")
            if not user_input.strip():
                st.markdown("""
                    <div style="background-color: #ffffff; border: 1px dashed #ddd6fe; border-radius: 8px; padding: 45px 20px; text-align: center;">
                        <p style="color: #4c1d95; font-size: 0.95rem; margin: 0; font-weight:500;">Provide a text prompt in the left panel to begin text generation.</p>
                    </div>
                """, unsafe_allow_html=True)
            elif trigger_button:
                with st.spinner("Processing GPT transformer sequence layers..."):
                    # Process input and generate text
                    inputs = tokenizer(user_input, return_tensors="pt")
                    with torch.no_grad():
                        outputs = model.generate(
                            **inputs,
                            max_length=len(inputs["input_ids"][0]) + gen_len,
                            do_sample=True,
                            temperature=temperature,
                            num_return_sequences=1,
                            pad_token_id=50256
                        )
                    
                    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
                    
                    # Output display card
                    st.markdown(f"""
                        <div class="output-card">
                            {generated_text}
                        </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("Click the 'Generate Completion' button above to run the prompt model.")