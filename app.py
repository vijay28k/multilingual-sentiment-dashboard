st.write("App is loading...")
import streamlit as st
import torch
from transformers import AutoTokenizer
from models.selective_model import SelectiveModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")

# Load model
model = SelectiveModel()
model.load_state_dict(torch.load("selective_model.pth", map_location=device))
model.to(device)
model.eval()

st.title("Smart Reading - Multilingual Text Understanding")

text = st.text_area("Enter your text:")

if st.button("Analyze"):
    inputs = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
