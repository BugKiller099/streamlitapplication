import streamlit as st
import torch
import librosa
import numpy as np
from g2p_en import G2p
from sota_model import Wav2Vec2MispronunciationDetector
from config import Config

# Initialize G2P (Grapheme-to-Phoneme)
g2p = G2p()

# Vocabulary Mapping (Must match your config)
PHO_TO_IDX = {
    "<unk>": 1, "AA": 2, "AE": 3, "AH": 4, "AO": 5, "AW": 6, "AY": 7, "B": 8, "CH": 9,
    "D": 10, "DH": 11, "EH": 12, "ER": 13, "EY": 14, "F": 15, "G": 16, "HH": 17,
    "IH": 18, "IY": 19, "JH": 20, "K": 21, "L": 22, "M": 23, "N": 24, "NG": 25,
    "OW": 26, "OY": 27, "P": 28, "R": 29, "S": 30, "SH": 31, "T": 32, "TH": 33,
    "UH": 34, "UW": 35, "V": 36, "W": 37, "Y": 38, "Z": 39, "ZH": 40,
}
IDX_TO_PHO = {v: k for k, v in PHO_TO_IDX.items()}
IDX_TO_PHO[0] = "" # CTC Blank

# --- AI LOGIC ---
@st.cache_resource
def load_model():
    cfg = Config()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Wav2Vec2MispronunciationDetector(cfg).to(dev)
    model.load_state_dict(torch.load("best_model.pt", map_location=dev, weights_only=True))
    model.eval()
    return model, dev

def run_ai_inference(audio_bytes, model, device):
    # Load audio from bytes
    y, _ = librosa.load(audio_bytes, sr=16000)
    # Normalize (Crucial!)
    y = (y - np.mean(y)) / (np.std(y) + 1e-7)
    
    input_values = torch.tensor(y, dtype=torch.float32).unsqueeze(0).to(device)
    lengths = torch.tensor([input_values.size(1)], device=device)
    
    with torch.no_grad():
        outputs = model(input_values, lengths)
        logits = outputs['ctc_log_probs'][0]
        
    # Greedy Decode
    pred_ids = torch.argmax(logits, dim=-1).unique_consecutive().tolist()
    return [IDX_TO_PHO[i] for i in pred_ids if i != 0]

# --- UI LAYOUT ---
st.set_page_config(page_title="VocalCoach AI", page_icon="🎤")
st.title("🎤 VocalCoach AI")
st.subheader("Master your English pronunciation with SOTA AI")

# Step 1: User Input
target_text = st.text_input("Enter the sentence you want to practice:", "Artificial Intelligence")

expected_phonemes = [p.rstrip('012') for p in g2p(target_text) if p != ' ']

# Step 2: Audio Upload/Recording
audio_file = st.file_uploader("Upload your recording (.wav)", type=["wav"])

if audio_file is not None:
    st.audio(audio_file)
    
    if st.button("Analyze My Speech"):
        with st.spinner("The Oxford Professor is listening..."):
            model, device = load_model()
            heard_phonemes = run_ai_inference(audio_file, model, device)
            
            # 1. CLEANING: Remove punctuation (like periods) from the teacher's list
           # --- SMART ALIGNMENT & VISUALS ---
            import re
            from difflib import SequenceMatcher

            st.write("### Pronunciation Analysis")
            
            # 1. CLEANING: Remove stress numbers and punctuation from the target
            # This prevents the AI from being "confused" by periods or commas
            expected_phonemes = [p.rstrip('012') for p in g2p(target_text) if p.strip() and re.match(r'\w+', p)]

            # 2. SEQUENCE ALIGNMENT: Find the best "fit" between Target and AI
            sm = SequenceMatcher(None, expected_phonemes, heard_phonemes)
            display_data = []

            # tag tells us: 'equal' (correct), 'replace' (mistake), 'delete' (skipped)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag == 'equal':
                    for i in range(i1, i2):
                        display_data.append({"target": expected_phonemes[i], "heard": "✔", "status": "correct"})
                elif tag == 'replace':
                    for i in range(i1, i2):
                        h = heard_phonemes[j1 + (i - i1)] if (j1 + (i - i1)) < j2 else "???"
                        display_data.append({"target": expected_phonemes[i], "heard": f"Heard: {h}", "status": "wrong"})
                elif tag == 'delete':
                    for i in range(i1, i2):
                        display_data.append({"target": expected_phonemes[i], "heard": "Skipped", "status": "skipped"})

            # 3. CALCULATE SCORE
            matches = sum(1 for d in display_data if d['status'] == 'correct')
            final_score = (matches / len(expected_phonemes)) * 100
            st.metric("Accuracy Score", f"{final_score:.1f}%")

            # 4. CSS FOR WRAPPING BOXES
            st.markdown("""
            <style>
            .phoneme-container { display: flex; flex-wrap: wrap; gap: 12px; padding: 15px; background-color: #1a1a1a; border-radius: 12px; }
            .chip { padding: 12px; border-radius: 10px; color: white; text-align: center; min-width: 75px; font-weight: bold; box-shadow: 0 4px 6px rgba(0,0,0,0.3); }
            .correct { background-color: #28a745; border-bottom: 5px solid #1e7e34; }
            .wrong { background-color: #dc3545; border-bottom: 5px solid #bd2130; }
            .skipped { background-color: #6c757d; border-bottom: 5px solid #495057; }
            .heard-label { font-size: 0.7rem; display: block; margin-top: 6px; opacity: 0.9; font-weight: normal; }
            </style>
            """, unsafe_allow_html=True)

            # 5. DRAW THE BOXES
            html_content = '<div class="phoneme-container">'
            for d in display_data:
                html_content += f'<div class="chip {d["status"]}">{d["target"]}<span class="heard-label">{d["heard"]}</span></div>'
            html_content += '</div>'
            st.markdown(html_content, unsafe_allow_html=True)
            
           

           

            st.info(f"**Full AI Transcription:** {' '.join(heard_phonemes)}")