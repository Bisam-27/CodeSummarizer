import os
import torch
import torch.nn as nn
import streamlit as st

# --------------------------
# Define the BiLSTM Model (must match training)
# --------------------------
class BiLSTMLM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super(BiLSTMLM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=1,
                            batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, vocab_size)

    def forward(self, x):
        embeds = self.embedding(x)
        out, _ = self.lstm(embeds)
        out = self.fc(out)
        return out


# --------------------------
# Streamlit UI
# --------------------------
st.set_page_config(page_title="AI Code Summarizer", page_icon="🤖", layout="wide")

st.markdown(
    """
    <style>
    body {
        background-color: #0e1117;
        color: #f0f0f5;
    }
    .stTextArea textarea {
        background-color: #1c1f26;
        color: #f0f0f5;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("🤖 AI Code Summarizer")
st.write("Upload your trained BiLSTM model `.pth` and summarize your code automatically.")

# Sidebar input for model path
st.sidebar.header("⚙️ Model Settings")
MODEL_PATH = st.sidebar.text_input(
    "Enter model path (.pth):",
    value=r"C:\Users\BISAM AHMAD\Downloads\completed_bilstm_model.pth"
)

# --------------------------
# Load Model
# --------------------------
device = torch.device("cpu")

# Dummy sizes (must match your trained config!)
vocab_size = 46   # set to the vocab size used in training
embed_dim = 100   # embedding dimension from training
hidden_dim = 128  # hidden dimension from training

model = BiLSTMLM(vocab_size=vocab_size, embed_dim=embed_dim, hidden_dim=hidden_dim).to(device)

if os.path.exists(MODEL_PATH):
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        st.sidebar.success("✅ Model loaded successfully!")
    except Exception as e:
        st.sidebar.error(f"❌ Error loading model: {e}")
else:
    st.sidebar.warning("⚠️ Model path does not exist. Please check your file path.")

# --------------------------
# User Input
# --------------------------
code_input = st.text_area("✍️ Paste your code here:", height=250)

if st.button("🔎 Summarize Code"):
    if code_input.strip() == "":
        st.warning("⚠️ Please paste some code to summarize.")
    else:
        # Placeholder: in real summarization, you'd preprocess code → tokens → model → decode → summary
        # Here we just simulate output for demonstration
        st.subheader("📄 Generated Summary:")
        st.write("This function handles input code and processes it for summation.")
