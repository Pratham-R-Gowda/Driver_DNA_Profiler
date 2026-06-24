import streamlit as st
import fastf1
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import math

st.set_page_config(page_title="F1 Driver DNA", page_icon="🧬", layout="wide")

st.title("🧬 F1 Driver DNA Profiler")
st.markdown("Every Formula 1 driver tackles a corner differently. This unsupervised machine learning dashboard extracts micro-telemetry to group drivers into distinct driving styles: **Point-and-Squirt Aggressors**, **Smooth Operators**, and **The Adaptables**.")

st.sidebar.header("🔧 Telemetry Controls")
selected_year = st.sidebar.selectbox("Season", [2023, 2022], index=0)
selected_track = st.sidebar.selectbox("Circuit", ["Italy", "Monaco", "Silverstone", "Spa", "Suzuka", "Bahrain"])
selected_session = st.sidebar.selectbox("Session", ["Q", "FP3", "FP2"], index=0, help="Qualifying (Q) usually shows the purest pushing driving style.")

st.sidebar.divider()
st.sidebar.markdown("**The Three Tribes:**\n* **Point & Squirt:** High Brake/Throttle, V-shape corners.\n* **Smooth Operators:** High Coasting/Momentum, U-shape corners.\n* **Adaptables:** Perfectly balanced.")

@st.cache_data(show_spinner=False)
def get_driver_dna(year, circuit, session_type):
    fastf1.Cache.enable_cache('f1_cache')
    session = fastf1.get_session(year, circuit, session_type)
    session.load(telemetry=True, weather=False, messages=False)
    
    # Grab the top 15 drivers (to filter out backmarkers/crashes)
    drivers = session.results['Abbreviation'].dropna().tolist()[:15]
    dna_data = []
    
    for drv in drivers:
        try:
            fast_lap = session.laps.pick_drivers(drv).pick_fastest()
            tel = fast_lap.get_telemetry()
            
            if tel.empty:
                continue
                
            total_points = len(tel)
            
            # Extract DNA Metrics
            full_throttle = (tel['Throttle'] == 100).sum() / total_points
            braking = (tel['Brake'] > 0).sum() / total_points
            coasting = ((tel['Throttle'] == 0) & (tel['Brake'] == 0)).sum() / total_points
            
            bottom_15 = int(total_points * 0.15)
            min_speed = tel.nsmallest(bottom_15, 'Speed')['Speed'].mean()
            
            dna_data.append({
                'Driver': drv,
                'Throttle Aggression': full_throttle,
                'Braking Intensity': braking,
                'Coasting %': coasting,
                'Cornering Speed': min_speed
            })
        except Exception:
            continue
            
    return pd.DataFrame(dna_data)

with st.spinner(f"Extracting 10Hz micro-telemetry for {selected_year} {selected_track}... (This takes a moment)"):
    dna_df = get_driver_dna(selected_year, selected_track, selected_session)

if dna_df.empty:
    st.error("Failed to load telemetry. Please try a different track or session.")
    st.stop()

features = ['Throttle Aggression', 'Braking Intensity', 'Coasting %', 'Cornering Speed']
X = dna_df[features]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# K-Means Clustering (3 Tribes)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
dna_df['Cluster'] = kmeans.fit_predict(X_scaled)

# PCA for 2D plotting
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
dna_df['PCA_1'] = X_pca[:, 0]
dna_df['PCA_2'] = X_pca[:, 1]
variance_explained = sum(pca.explained_variance_ratio_) * 100

col1, col2 = st.columns(2)

with col1:
    st.subheader(f"Data Compression (PCA Variance: {variance_explained:.1f}%)")
    fig_pca, ax_pca = plt.subplots(figsize=(8, 6))
    sns.set_theme(style="whitegrid")
    
    sns.scatterplot(
        x='PCA_1', y='PCA_2', hue='Cluster', palette='viridis',
        data=dna_df, s=150, edgecolor='black', ax=ax_pca, legend=False
    )
    
    for i in range(dna_df.shape[0]):
        ax_pca.text(
            dna_df['PCA_1'][i] + 0.05, dna_df['PCA_2'][i] + 0.05, 
            dna_df['Driver'][i], fontsize=10, weight='bold'
        )
        
    ax_pca.set_title("Driver Similarity Scatter Plot", fontweight='bold')
    ax_pca.set_xlabel("Principal Component 1")
    ax_pca.set_ylabel("Principal Component 2")
    st.pyplot(fig_pca)
    
    st.info("Drivers grouped closely together approach corners with the exact same driving style, regardless of car pace.")

with col2:
    st.subheader("Tribal DNA Profiles (Radar Chart)")
    
    cluster_means = dna_df.groupby('Cluster')[features].mean().reset_index()
    scaler_radar = MinMaxScaler()
    scaled_feats = scaler_radar.fit_transform(cluster_means[features])
    
    N = len(features)
    angles = [n / float(N) * 2 * math.pi for n in range(N)]
    angles += angles[:1]
    
    fig_radar, ax_radar = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    plt.xticks(angles[:-1], features, color='black', size=11, fontweight='bold')
    ax_radar.set_rlabel_position(0)
    plt.yticks([0.25, 0.5, 0.75, 1.0], ["", "", "", ""], color="grey", size=8)
    plt.ylim(0, 1.1)
    
    colors = sns.color_palette('viridis', n_colors=3)
    
    for i in range(3):
        values = scaled_feats[i].flatten().tolist()
        values += values[:1]
        ax_radar.plot(angles, values, linewidth=3, linestyle='solid', label=f"Cluster {i}", color=colors[i])
        ax_radar.fill(angles, values, alpha=0.25, color=colors[i])
        
    plt.legend(loc='upper right', bbox_to_anchor=(1.2, 1.1), fontsize=10)
    st.pyplot(fig_radar)

st.divider()

st.subheader("Raw DNA Extraction Table")
st.dataframe(dna_df[['Driver', 'Cluster'] + features].sort_values(by='Cluster'), use_container_width=True)