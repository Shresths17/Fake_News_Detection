# in streamlit_app.py
import joblib, torch, streamlit as st
from lnn_script import LNNClassifier, clean_text, text_to_indices  # adapt imports

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tok = joblib.load('lnn_tokenizer.jb')
stoi = tok['stoi']
model = LNNClassifier(vocab_size=len(tok['itos']), embed_dim=64, hidden_units=64, out_classes=2)
model.load_state_dict(torch.load('lnn_ltc_model.pt', map_location=device))
model.to(device)
model.eval()

text = st.text_area("News Article:")
if st.button("Check"):
    t = clean_text(text)
    ids = text_to_indices(t, stoi, max_len=128)
    xb = torch.tensor([ids], dtype=torch.long).to(device)
    logits = model(xb)
    pred = logits.argmax(dim=1).item()
    st.success("Real" if pred==1 else "Fake")
