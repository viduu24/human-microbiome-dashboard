# About.py  (entry point of the human dashboard)
import streamlit as st

DEVELOPER = "Vidushi Bhar"
DEVELOPER_ROLE = "Data Science Research Assistant, M.S. Data Science, Michigan State University"
PI = "Dr. M. Eric Benbow"
PI_ROLE = "Principal Investigator, Benbow Lab, Michigan State University"

st.set_page_config(page_title="About / README", layout="wide")
st.title("About this dashboard")
st.caption("Human Microbiome Dashboard: body-site comparison")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Developer")
    st.markdown(f"**{DEVELOPER}**  \n{DEVELOPER_ROLE}")
with c2:
    st.subheader("Principal investigator")
    st.markdown(f"**{PI}**  \n{PI_ROLE}")

st.header("What is this website?")
st.markdown(
    "An interactive tool for exploring the bacteria found at three human body sites (**mouth, nose and rectum**), "
    "built from 16S sequencing data processed in QIIME 2. It lets you compare how diverse each body site is, which "
    "bacteria live where, and how communities change with post-mortem interval (PMI) and other sample information. "
    "No coding is needed: pick options in the sidebar and the plots and tests update."
)

st.header("What the website has")
st.markdown("""
| Page | What it shows |
|---|---|
| **Dataset Details** | What is in each table: sizes, metadata columns, missing values, samples per body site and donor, sequencing depth, most common ASVs and taxa |
| **Data Overview** | How many samples and donors, sequencing depth per sample, and how many samples are lost at each rarefaction depth |
| **Body Site Comparison** | Alpha diversity (diversity inside a sample) and beta diversity (differences between samples) across body sites, with statistical tests |
| **Taxa by Body Site** | Which bacterial groups are most common at each site, which differ between sites, and a look at any single taxon |
| **Diversity by Variable** | Diversity across PMI, season and other variables |
| **Taxa over PMI** | How chosen bacterial groups rise or fall along PMI or another ordered variable |
| **Differential Abundance** | Which bacteria differ between groups (ANCOM, a method built for percentage data) |
| **Taxa Heatmap** | Samples and bacterial groups in one picture |
| **Machine learning** | Models that test whether the bacteria can predict body site, PMI group, sex or other labels, always tested on individuals the model has not seen |
""")
st.markdown(
    "Most analysis pages also have an optional **Also split by** setting, so you can look at a second variable "
    "such as sex or country alongside body site."
)

st.header("Key terms")
st.markdown("""
- **ASV**: a distinct DNA sequence, roughly one type of bacterium. **Taxon**: a named group of bacteria (phylum is broad, genus is specific).
- **Rarefaction**: randomly subsampling every sample to the same number of reads so deeply sequenced samples do not look falsely diverse.
- **Alpha diversity** (Observed ASVs, Shannon, Pielou, Simpson): richness and evenness inside one sample.
- **Beta diversity** (Bray-Curtis, Jaccard) and **PCoA**: how different samples are, drawn so similar samples sit close together.
- **PERMANOVA**: tests whether groups separate more than chance would give. Where possible it permutes within donor.
- **Relative abundance**: each taxon as a percentage of a sample's reads.
""")

st.header("Reading results sensibly")
st.markdown("""
- A small p-value means *unlikely to be chance*, not *important*. Look at the effect size (R²) too.
- The same person can contribute samples from several body sites, so paired tests are used where they apply.
- Percentages add up to 100%, so when one taxon rises others must fall. Treat results as leads, not proof.
- Groups with few samples are noisy, and very low-read samples are dropped.
""")
st.caption(f"Developed by {DEVELOPER} for the Benbow Lab under {PI}.")
