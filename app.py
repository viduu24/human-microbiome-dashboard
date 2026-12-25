# app.py -- entry point. Only sets the sidebar order (About first); every page lives in its own file.
import streamlit as st

pg = st.navigation([
    st.Page("About.py", title="About", default=True),
    st.Page("pages/0_Dataset_Details.py", title="Dataset Details"),
    st.Page("pages/1_Data_Overview.py", title="Data Overview"),
    st.Page("pages/1_Body_Site_Comparison.py", title="Body Site Comparison"),
    st.Page("pages/2_Taxa_by_Body_Site.py", title="Taxa by Body Site"),
    st.Page("pages/3_Diversity_by_Variable.py", title="Diversity by Variable"),
    st.Page("pages/4_Taxa_over_PMI.py", title="Taxa over PMI"),
    st.Page("pages/5_Differential_Abundance.py", title="Differential Abundance"),
    st.Page("pages/6_Taxa_Heatmap.py", title="Taxa Heatmap"),
    st.Page("pages/8_Predict_ML.py", title="Machine Learning"),
])
pg.run()