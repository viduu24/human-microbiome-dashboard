# Human decomposition microbiome dashboard
Copy into `data/`:
- `ASV_table.csv`      samples x ASVs (from make_asv_table_wholebody.R)
- `metadata.csv`       copy of merged_level-7_metadata.csv
- `taxa_counts.csv`    copy of merged_level-7_counts.csv
- `taxa_taxonomy.csv`  copy of merged_level-7_taxonomy.csv
Run: `pip install -r requirements.txt` then `python -m streamlit run app.py`

Pages: Home (QC) | 1 Body site comparison | 2 Taxa by body site | 3 Diversity by variable |
4 Taxa over PMI | 5 Differential abundance (ANCOM) | 6 Taxa heatmap | 7 Co-occurrence network
(Pages 1 and 3 use the ASV table; pages 2 and 4-7 use the named taxa from the level-7 files.)
