
"""
AI Text Summarization App
Summarizes long text, .txt and .pdf files using BART models.
Runs locally. No API key needed.
"""

import streamlit as st
from pypdf import PdfReader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Text Summarizer",
    page_icon="📝",
    layout="wide"
)


# --------------------------------------------------
# 2. CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(135deg, #0f172a, #1e293b);
    color: white;
}

/* Main heading */
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #38bdf8;
    text-align: center;
    margin-bottom: 5px;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #cbd5e1;
    font-size: 17px;
    margin-bottom: 30px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #111827;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #2563eb, #06b6d4);
    color: white;
    border: none;
    border-radius: 10px;
    height: 45px;
    font-weight: bold;
    width: 100%;
}

.stButton > button:hover {
    background: #0284c7;
    color: white;
    border: none;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: #1e293b;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #334155;
}

/* Text areas */
textarea {
    border-radius: 12px !important;
}

/* File uploader */
div[data-testid="stFileUploader"] {
    background: #1e293b;
    padding: 15px;
    border-radius: 12px;
}

/* Headings */
h1, h2, h3 {
    color: #38bdf8;
}

/* Divider */
hr {
    border-color: #334155;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. MODEL CONFIGURATION
# --------------------------------------------------

MODELS = {
    "DistilBART (Faster, Lighter)": "sshleifer/distilbart-cnn-12-6",
    "BART Large (Better Quality)": "facebook/bart-large-cnn",
}


# Summary lengths
LENGTHS = {
    "Short": (30, 80),
    "Medium": (60, 150),
    "Long": (100, 250),
}


CHUNK_WORDS = 600


# --------------------------------------------------
# 4. LOAD MODEL
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading AI Model...")
def load_model(model_id: str):

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_id,
        use_safetensors=True
    )

    return tokenizer, model


# --------------------------------------------------
# 5. SPLIT TEXT INTO CHUNKS
# --------------------------------------------------

def chunk_text(text: str, size: int = CHUNK_WORDS):

    words = text.split()

    return [
        " ".join(words[i:i + size])
        for i in range(0, len(words), size)
    ]


# --------------------------------------------------
# 6. SUMMARIZE EACH CHUNK
# --------------------------------------------------

def summarize_chunk(
    text,
    tokenizer,
    model,
    min_len,
    max_len
):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    ids = model.generate(
        **inputs,
        min_length=min_len,
        max_length=max_len,
        num_beams=4,
        length_penalty=2.0,
        no_repeat_ngram_size=3,
        early_stopping=True
    )

    return tokenizer.decode(
        ids[0],
        skip_special_tokens=True
    )


# --------------------------------------------------
# 7. COMPLETE SUMMARIZATION FUNCTION
# --------------------------------------------------

def summarize(
    text,
    tokenizer,
    model,
    min_len,
    max_len
):

    chunks = chunk_text(text)

    progress = st.progress(
        0.0,
        text="Summarizing document..."
    )

    parts = []

    for i, chunk in enumerate(chunks, 1):

        words = len(chunk.split())

        parts.append(
            summarize_chunk(
                chunk,
                tokenizer,
                model,
                min(min_len, max(1, words // 2)),
                max_len
            )
        )

        progress.progress(
            i / len(chunks),
            text=f"Summarized chunk {i}/{len(chunks)}"
        )

    progress.empty()

    combined = " ".join(parts)

    # Merge summaries if required
    if len(chunks) > 1 and len(combined.split()) > CHUNK_WORDS:

        combined = summarize_chunk(
            combined,
            tokenizer,
            model,
            min_len,
            max_len * 2
        )

    return combined


# --------------------------------------------------
# 8. READ PDF FILE
# --------------------------------------------------

def read_pdf(file):

    reader = PdfReader(file)

    return "\n".join(
        page.extract_text() or ""
        for page in reader.pages
    )


# --------------------------------------------------
# 9. SIDEBAR SETTINGS
# --------------------------------------------------

st.sidebar.title("⚙️ Settings")

st.sidebar.markdown("---")

st.sidebar.subheader("🤖 AI Model")

model_name = st.sidebar.selectbox(
    "Choose Model",
    list(MODELS.keys())
)

st.sidebar.markdown("---")

st.sidebar.subheader("📏 Summary Length")

length = st.sidebar.radio(
    "Choose Summary Length",
    list(LENGTHS.keys()),
    index=1
)

st.sidebar.markdown("---")

st.sidebar.info(
    "This application uses BART AI models "
    "to generate summaries locally."
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "📝 AI Text Summarizer | Powered by BART"
)


# --------------------------------------------------
# 10. MAIN PAGE HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">📝 AI Text Summarizer</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
    Transform lengthy documents into clear,
    concise summaries using Artificial Intelligence.
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# 11. TEXT INPUT SECTION
# --------------------------------------------------

st.subheader("📄 Upload Your Document")

source = st.radio(
    "Choose Input Method",
    ["✍️ Paste Text", "📁 Upload File"],
    horizontal=True
)

text = ""

if source == "✍️ Paste Text":

    text = st.text_area(
        "Enter your text",
        height=300,
        placeholder="Paste your article, notes, research paper or report here..."
    )

else:

    file = st.file_uploader(
        "Upload your document",
        type=["txt", "pdf"]
    )

    if file:

        if file.name.lower().endswith(".pdf"):

            text = read_pdf(file)

        else:

            text = file.read().decode(
                "utf-8",
                errors="ignore"
            )

        with st.expander("👁️ Preview Uploaded Document"):

            st.write(text[:3000])

            if len(text) > 3000:
                st.caption("Preview limited to first 3000 characters.")


# --------------------------------------------------
# 12. SUMMARIZE BUTTON
# --------------------------------------------------

st.markdown("---")

if st.button("⚡ Generate Summary", type="primary"):

    word_count = len(text.split())

    if word_count < 50:

        st.warning(
            "⚠️ Please provide at least 50 words of text."
        )

    else:

        with st.spinner("🤖 AI is analyzing your document..."):

            tokenizer, model = load_model(
                MODELS[model_name]
            )

            min_len, max_len = LENGTHS[length]

            summary = summarize(
                text,
                tokenizer,
                model,
                min_len,
                max_len
            )

        # --------------------------------------------------
        # 13. SUMMARY STATISTICS
        # --------------------------------------------------

        s_count = len(summary.split())

        reduction = 100 - (
            s_count * 100 // word_count
        )

        st.success(
            "✅ Summary Generated Successfully!"
        )

        st.divider()

        st.subheader("📊 Summary Statistics")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Original Words",
                word_count
            )

        with col2:

            st.metric(
                "Summary Words",
                s_count
            )

        with col3:

            st.metric(
                "Text Reduction",
                f"{reduction}%"
            )

        st.divider()

        # --------------------------------------------------
        # 14. DISPLAY RESULTS
        # --------------------------------------------------

        st.subheader("📑 Summary Results")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("### 📄 Original Text")

            st.caption(
                f"Total Words: {word_count}"
            )

            st.text_area(
                "Original Document",
                text[:5000],
                height=350,
                disabled=True
            )

        with col2:

            st.markdown("### ✨ AI Generated Summary")

            st.caption(
                f"Summary Words: {s_count}"
            )

            st.text_area(
                "Generated Summary",
                summary,
                height=350,
                disabled=True
            )

            st.download_button(
                "⬇️ Download Summary",
                data=summary,
                file_name="summary.txt",
                mime="text/plain",
                use_container_width=True
            )


# --------------------------------------------------
# 15. FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#94a3b8;">
        📝 AI Text Summarizer
        <br>
        Built using Python, Streamlit and BART Models
        <br>
        <small>Local AI Document Summarization</small>
    </div>
    """,
    unsafe_allow_html=True
)
