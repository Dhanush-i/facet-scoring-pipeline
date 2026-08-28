import streamlit as st
import json
import time
from pathlib import Path

# Add project root to path so we can import pipeline
import sys
sys.path.insert(0, str(Path(__file__).parent))
import pipeline as plp

st.set_page_config(page_title="Facet Scoring AI Pipeline", page_icon="🧩", layout="wide")

st.title("🧩 Facet Scoring AI Pipeline")
st.markdown("An interactive UI for the Retrieve-then-Batch scoring pipeline. Built to easily demonstrate the baseline to stakeholders.")

# Initialise data
@st.cache_resource
def load_data():
    if not plp.ENRICHED_CSV.exists():
        st.error(f"Cannot find {plp.ENRICHED_CSV}. Please run preprocess_facets.py first.")
        st.stop()
    facets = plp.load_facets(plp.ENRICHED_CSV)
    embs = plp.build_facet_index(facets)
    return facets, embs

with st.spinner("Loading Facet Catalogue & Embedding Index..."):
    plp._facet_data, plp._facet_embeddings = load_data()

st.sidebar.header("Pipeline Settings")
use_llm = st.sidebar.checkbox("Use LLM (phi-2)", value=False, help="Uncheck to use fast heuristic fallback scoring.")
top_k = st.sidebar.slider("Top-K Facets Retrieved", min_value=5, max_value=50, value=30, step=5)
batch_size = st.sidebar.slider("Batch Size (facets/prompt)", min_value=1, max_value=20, value=10, step=1)

conv_text = st.text_area(
    "Enter a conversation snippet:", 
    height=150, 
    value="I quit my corporate job last month without another offer lined up. I love taking risks and jumping into the unknown. But to be honest, I sometimes worry I've made a huge mistake and feel a bit desperate.",
    help="Type any text here and the AI will score behavioral facets based on the conversational evidence."
)

if st.button("Score Conversation", type="primary"):
    start_time = time.time()
    
    with st.status("Running pipeline...", expanded=True) as status:
        st.write("1️⃣ Embedding conversation text...")
        st.write("2️⃣ Retrieving top-K facets via cosine similarity...")
        st.write(f"3️⃣ Scoring facets in batches of {batch_size} (LLM: {use_llm})...")
        
        results = plp.run_pipeline(conv_text, top_k=top_k, batch_size=batch_size, use_llm=use_llm)
        
        status.update(label=f"Complete in {time.time() - start_time:.2f}s!", state="complete", expanded=False)
        
    st.subheader("Extracted Facets")
    
    col_scored, col_abstain = st.columns(2)
    
    scored_items = [r for r in results['results'] if r['score'] is not None]
    abstain_items = [r for r in results['results'] if r['score'] is None]
    
    with col_scored:
        st.markdown(f"**Scored Facets ({len(scored_items)})**")
        for item in scored_items:
            st.success(f"**{item['facet_name']}** (Score: {item['score']}/5)  \n*Confidence:* {item['confidence']}  \n*Evidence:* {item['evidence']}")
            
    with col_abstain:
        st.markdown(f"**Abstained Facets ({len(abstain_items)})**")
        for item in abstain_items:
            st.warning(f"**{item['facet_name']}**  \n*Reason:* {item['evidence']}")
            
    with st.expander("View Raw JSON Output"):
        st.json(results)
