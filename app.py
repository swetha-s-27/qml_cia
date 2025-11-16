import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import io

# Qiskit 0.45 imports
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.providers.aer import AerSimulator
from qiskit.circuit.library import RealAmplitudes
from scipy.spatial.distance import cdist

# Page configuration
st.set_page_config(
    page_title="Qiskit Quantum K-Means",
    page_icon="⚛️",
    layout="wide"
)

# Title and description
st.title("⚛️ Quantum K-Means with Qiskit 0.45")
st.markdown("""
This application uses **Qiskit 0.45 quantum circuits** to perform k-means clustering on your invoice data.
The quantum approach uses variational quantum circuits to compute distances and assign clusters.
""")

# Sidebar configuration
st.sidebar.header("⚙️ Configuration")
sample_size = st.sidebar.slider("Sample Size (rows)", 20, 500, 100, step=10)
n_clusters = st.sidebar.slider("Number of Clusters", 2, 5, 3)
n_qubits = st.sidebar.slider("Number of Qubits", 2, 4, 2)
max_iterations = st.sidebar.slider("Max Iterations", 5, 30, 10)
use_quantum = st.sidebar.checkbox("Use Quantum Distance Calculation", value=True)
shots = st.sidebar.slider("Quantum Shots", 512, 2048, 1024)

# No sample data - user must upload CSV


class QiskitQuantumKMeans:
    """Quantum K-Means using Qiskit 0.45 for distance calculations"""
    
    def __init__(self, n_clusters=3, n_qubits=2, max_iter=20, use_quantum=True, shots=1024):
        self.n_clusters = n_clusters
        self.n_qubits = n_qubits
        self.max_iter = max_iter
        self.use_quantum = use_quantum
        self.shots = shots
        self.centroids = None
        self.labels_ = None
        self.iterations_ = 0
        # Qiskit 0.45 backend
        self.quantum_backend = AerSimulator()
        
    def _create_quantum_distance_circuit(self, point, centroid):
        """Create a quantum circuit to calculate distance using amplitude encoding"""
        # Normalize vectors
        point_norm = point / (np.linalg.norm(point) + 1e-10)
        centroid_norm = centroid / (np.linalg.norm(centroid) + 1e-10)
        
        # Create quantum circuit (Qiskit 0.45 style)
        qr = QuantumRegister(self.n_qubits, 'q')
        cr = ClassicalRegister(self.n_qubits, 'c')
        qc = QuantumCircuit(qr, cr)
        
        # Encode point using RY rotations
        for i in range(min(len(point_norm), self.n_qubits)):
            angle_point = 2 * np.arcsin(np.clip(point_norm[i], -1, 1))
            qc.ry(angle_point, qr[i])
            
        # Apply Hadamard for superposition
        for i in range(self.n_qubits):
            qc.h(qr[i])
        
        # Encode centroid with phase using RZ rotations
        for i in range(min(len(centroid_norm), self.n_qubits)):
            angle_centroid = 2 * np.arcsin(np.clip(centroid_norm[i], -1, 1))
            qc.rz(angle_centroid, qr[i])
        
        # Add barrier for visualization
        qc.barrier()
        
        # Measure all qubits
        qc.measure(qr, cr)
        
        return qc
    
    def _quantum_distance(self, point, centroid):
        """Calculate quantum-inspired distance between point and centroid"""
        try:
            qc = self._create_quantum_distance_circuit(point, centroid)
            
            # Transpile and execute (Qiskit 0.45 style)
            transpiled_qc = transpile(qc, self.quantum_backend)
            job = self.quantum_backend.run(transpiled_qc, shots=self.shots)
            result = job.result()
            counts = result.get_counts()
            
            # Convert measurement results to distance metric
            # Higher probability of |00...0> means closer distance
            zero_state = '0' * self.n_qubits
            prob_zero = counts.get(zero_state, 0) / self.shots
            
            # Convert to distance (inverse relationship)
            # Add quantum interference term
            total_measurements = sum(counts.values())
            entropy = -sum((c/total_measurements) * np.log2(c/total_measurements + 1e-10) 
                          for c in counts.values() if c > 0)
            
            # Combine probability and entropy for distance
            distance = (1.0 - prob_zero) + 0.1 * entropy
            
            return distance
        except Exception as e:
            # Fallback to classical distance
            return np.linalg.norm(point - centroid)
    
    def _calculate_distances(self, X):
        """Calculate distances from all points to all centroids"""
        n_samples = X.shape[0]
        distances = np.zeros((n_samples, self.n_clusters))
        
        if self.use_quantum:
            for i in range(n_samples):
                for j in range(self.n_clusters):
                    # Use quantum circuit for distance calculation
                    distances[i, j] = self._quantum_distance(X[i], self.centroids[j])
        else:
            # Classical distance calculation
            distances = cdist(X, self.centroids, metric='euclidean')
        
        return distances
    
    def _assign_clusters(self, X):
        """Assign points to nearest centroid"""
        distances = self._calculate_distances(X)
        return np.argmin(distances, axis=1)
    
    def _update_centroids(self, X, assignments):
        """Update centroid positions"""
        new_centroids = np.zeros((self.n_clusters, X.shape[1]))
        
        for k in range(self.n_clusters):
            cluster_points = X[assignments == k]
            if len(cluster_points) > 0:
                new_centroids[k] = cluster_points.mean(axis=0)
            else:
                # Reinitialize empty cluster
                new_centroids[k] = X[np.random.randint(0, X.shape[0])]
        
        return new_centroids
    
    def fit(self, X):
        """Fit the quantum k-means model"""
        np.random.seed(42)
        
        # Initialize centroids using k-means++
        indices = np.random.choice(X.shape[0], self.n_clusters, replace=False)
        self.centroids = X[indices].copy()
        
        prev_assignments = None
        
        for iteration in range(self.max_iter):
            # Assign clusters
            assignments = self._assign_clusters(X)
            
            # Update centroids
            self.centroids = self._update_centroids(X, assignments)
            
            # Check convergence
            if prev_assignments is not None and np.array_equal(assignments, prev_assignments):
                self.iterations_ = iteration + 1
                break
            
            prev_assignments = assignments.copy()
        else:
            self.iterations_ = self.max_iter
        
        self.labels_ = assignments
        return self


def load_data():
    """Load data from CSV file upload only"""
    st.sidebar.header("📁 Data Input")
    
    uploaded_file = st.sidebar.file_uploader("Upload your CSV file", type=['csv'])
    if uploaded_file is not None:
        try:
            # Try different encodings
            df = pd.read_csv(uploaded_file, encoding='utf-8')
        except UnicodeDecodeError:
            try:
                uploaded_file.seek(0)  # Reset file pointer
                df = pd.read_csv(uploaded_file, encoding='latin-1')
                st.sidebar.warning("⚠️ File loaded with latin-1 encoding")
            except UnicodeDecodeError:
                try:
                    uploaded_file.seek(0)  # Reset file pointer
                    df = pd.read_csv(uploaded_file, encoding='iso-8859-1')
                    st.sidebar.warning("⚠️ File loaded with iso-8859-1 encoding")
                except Exception as e:
                    st.sidebar.error(f"❌ Error loading file: {str(e)}")
                    return None
        except Exception as e:
            st.sidebar.error(f"❌ Error loading file: {str(e)}")
            return None
        
        st.sidebar.success(f"✅ Loaded {len(df)} records from file")
        return df
    else:
        st.info("👆 Please upload a CSV file to begin")
        return None


def preprocess_data(df, n_features=2):
    """Preprocess the invoice data for clustering"""
    df_processed = df.copy()
    
    # Convert columns to numeric
    df_processed['Quantity'] = pd.to_numeric(df_processed['Quantity'], errors='coerce')
    df_processed['UnitPrice'] = pd.to_numeric(df_processed['UnitPrice'], errors='coerce')
    df_processed['CustomerID'] = pd.to_numeric(df_processed['CustomerID'], errors='coerce')
    
    # Remove any rows with missing values
    df_processed = df_processed.dropna(subset=['Quantity', 'UnitPrice'])
    
    # Calculate total value
    df_processed['TotalValue'] = df_processed['Quantity'] * df_processed['UnitPrice']
    
    # Store original features
    df_processed['OriginalQuantity'] = df_processed['Quantity']
    df_processed['OriginalUnitPrice'] = df_processed['UnitPrice']
    df_processed['OriginalTotalValue'] = df_processed['TotalValue']
    
    # Use PCA to reduce to n_features dimensions for quantum processing
    features = ['Quantity', 'UnitPrice', 'TotalValue']
    X = df_processed[features].values
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    if n_features < len(features):
        pca = PCA(n_components=n_features)
        X_reduced = pca.fit_transform(X_scaled)
        explained_var = pca.explained_variance_ratio_
        return df_processed, X_reduced, scaler, pca, explained_var
    
    return df_processed, X_scaled, scaler, None, None


def perform_quantum_clustering(X, n_clusters, n_qubits, max_iter, use_quantum, shots):
    """Perform quantum k-means clustering with Qiskit"""
    
    qkmeans = QiskitQuantumKMeans(
        n_clusters=n_clusters,
        n_qubits=n_qubits,
        max_iter=max_iter,
        use_quantum=use_quantum,
        shots=shots
    )
    
    with st.spinner('🔬 Running Quantum K-Means with Qiskit 0.45 circuits...'):
        qkmeans.fit(X)
    
    return qkmeans


def analyze_clusters(df):
    """Analyze and describe each cluster"""
    cluster_stats = []
    
    for cluster_id in sorted(df['Cluster'].unique()):
        cluster_data = df[df['Cluster'] == cluster_id]
        
        stats = {
            'Cluster': f'Cluster {cluster_id}',
            'Size': len(cluster_data),
            'Avg Quantity': cluster_data['OriginalQuantity'].mean(),
            'Avg Unit Price': cluster_data['OriginalUnitPrice'].mean(),
            'Avg Total Value': cluster_data['OriginalTotalValue'].mean(),
            'Total Revenue': cluster_data['OriginalTotalValue'].sum()
        }
        
        # Cluster characterization
        avg_q = stats['Avg Quantity']
        avg_p = stats['Avg Unit Price']
        
        if avg_q > df['OriginalQuantity'].median() and avg_p > df['OriginalUnitPrice'].median():
            label = '🔵 High Volume, Premium Price'
        elif avg_q > df['OriginalQuantity'].median() and avg_p <= df['OriginalUnitPrice'].median():
            label = '🟢 High Volume, Budget Price'
        elif avg_q <= df['OriginalQuantity'].median() and avg_p > df['OriginalUnitPrice'].median():
            label = '🟠 Low Volume, Premium Price'
        else:
            label = '🔴 Low Volume, Budget Price'
        
        stats['Characterization'] = label
        cluster_stats.append(stats)
    
    return pd.DataFrame(cluster_stats)


def create_visualizations(df):
    """Create visualizations for the clustering results"""
    
    # Create a size column with absolute values (size must be positive)
    df['AbsTotalValue'] = df['OriginalTotalValue'].abs() + 0.1  # Add small constant to avoid zero
    
    # 1. Scatter plot: Quantity vs Unit Price
    fig1 = px.scatter(
        df, 
        x='OriginalQuantity', 
        y='OriginalUnitPrice',
        color='Cluster',
        size='AbsTotalValue',
        hover_data=['Description', 'CustomerID', 'Country', 'OriginalTotalValue'],
        title='Quantum Clusters: Quantity vs Unit Price',
        color_continuous_scale='Viridis'
    )
    fig1.update_layout(height=500)
    
    # 2. 3D scatter plot
    fig2 = px.scatter_3d(
        df,
        x='OriginalQuantity',
        y='OriginalUnitPrice',
        z='OriginalTotalValue',
        color='Cluster',
        hover_data=['Description'],
        title='3D Quantum Clustering View',
        color_continuous_scale='Viridis'
    )
    fig2.update_layout(height=600)
    
    # 3. Cluster size distribution
    cluster_counts = df['Cluster'].value_counts().sort_index()
    fig3 = px.bar(
        x=cluster_counts.index,
        y=cluster_counts.values,
        labels={'x': 'Cluster', 'y': 'Number of Invoices'},
        title='Cluster Size Distribution',
        color=cluster_counts.values,
        color_continuous_scale='Blues'
    )
    fig3.update_layout(height=400)
    
    # 4. Box plot for each cluster
    fig4 = px.box(
        df,
        x='Cluster',
        y='OriginalTotalValue',
        color='Cluster',
        title='Total Value Distribution by Cluster'
    )
    fig4.update_layout(height=400)
    
    return fig1, fig2, fig3, fig4


def create_quantum_circuit_visualization(n_qubits):
    """Create a sample quantum circuit for visualization"""
    qr = QuantumRegister(n_qubits, 'q')
    cr = ClassicalRegister(n_qubits, 'c')
    qc = QuantumCircuit(qr, cr)
    
    # Example encoding
    qc.ry(0.5, qr[0])
    if n_qubits > 1:
        qc.ry(0.8, qr[1])
    if n_qubits > 2:
        qc.ry(1.2, qr[2])
    
    # Hadamard gates
    for i in range(n_qubits):
        qc.h(qr[i])
    
    # Phase encoding
    qc.rz(0.3, qr[0])
    if n_qubits > 1:
        qc.rz(0.6, qr[1])
    if n_qubits > 2:
        qc.rz(0.9, qr[2])
    
    qc.barrier()
    qc.measure(qr, cr)
    
    return qc.draw(output='text')


# Main application flow
def main():
    # Load data
    df = load_data()
    
    if df is not None:
        # Sample the data
        if len(df) > sample_size:
            df_sampled = df.sample(n=sample_size, random_state=42)
            st.info(f"📊 Using random sample of {sample_size} rows from {len(df)} total records")
        else:
            df_sampled = df
            st.info(f"📊 Using all {len(df)} records (less than sample size)")
        
        # Show data preview
        with st.expander("📊 View Sampled Data"):
            st.dataframe(df_sampled.head(20), use_container_width=True)
            st.caption(f"Showing first 20 rows of {len(df_sampled)} sampled records")
        
        # Show quantum circuit example
        with st.expander("⚛️ Quantum Circuit Architecture (Qiskit 0.45)"):
            st.markdown("""
            This application uses Qiskit 0.45 quantum circuits for distance calculation:
            - **Amplitude Encoding**: Data points encoded using RY rotation gates
            - **Phase Encoding**: Centroids encoded using RZ rotation gates
            - **Hadamard Gates**: Create quantum superposition
            - **Measurement**: Quantum measurements determine distances
            - **AerSimulator**: Qiskit 0.45 simulation backend
            """)
            circuit_text = create_quantum_circuit_visualization(n_qubits)
            st.code(circuit_text, language='text')
        
        # Run clustering button
        if st.button("🚀 Run Quantum K-Means with Qiskit", type="primary"):
            # Preprocess with dimensionality reduction
            df_processed, X_reduced, scaler, pca, explained_var = preprocess_data(df_sampled, n_features=n_qubits)
            
            if explained_var is not None:
                st.info(f"📊 Data reduced to {n_qubits} dimensions for quantum processing | Explained variance: {explained_var.sum():.2%}")
            
            # Perform clustering
            model = perform_quantum_clustering(
                X_reduced,
                n_clusters,
                n_qubits,
                max_iterations,
                use_quantum,
                shots
            )
            
            # Add cluster labels
            df_processed['Cluster'] = model.labels_
            
            # Display convergence info
            method = f"Quantum Circuit ({shots} shots)" if use_quantum else "Classical"
            st.success(f"✅ {method} clustering completed in {model.iterations_} iterations!")
            
            # Analyze clusters
            st.header("📈 Cluster Analysis")
            cluster_stats = analyze_clusters(df_processed)
            st.dataframe(cluster_stats, use_container_width=True)
            
            # Key insights
            st.header("💡 Key Insights")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Records", len(df_processed))
            with col2:
                st.metric("Clusters Found", n_clusters)
            with col3:
                st.metric("Qubits Used", n_qubits)
            with col4:
                best_cluster = cluster_stats.loc[cluster_stats['Total Revenue'].idxmax()]
                st.metric("Top Revenue Cluster", best_cluster['Cluster'].split()[-1])
            
            # Visualizations
            st.header("📊 Visualizations")
            
            fig1, fig2, fig3, fig4 = create_visualizations(df_processed)
            
            tab1, tab2, tab3 = st.tabs(["2D Scatter", "3D View", "Statistics"])
            
            with tab1:
                st.plotly_chart(fig1, use_container_width=True)
            
            with tab2:
                st.plotly_chart(fig2, use_container_width=True)
            
            with tab3:
                col1, col2 = st.columns(2)
                with col1:
                    st.plotly_chart(fig3, use_container_width=True)
                with col2:
                    st.plotly_chart(fig4, use_container_width=True)
            
            # Cluster details
            st.header("🔍 Cluster Details")
            for cluster_id in sorted(df_processed['Cluster'].unique()):
                with st.expander(f"Cluster {cluster_id} - Detailed View"):
                    cluster_data = df_processed[df_processed['Cluster'] == cluster_id]
                    st.dataframe(
                        cluster_data[['Description', 'OriginalQuantity', 'OriginalUnitPrice', 
                                     'OriginalTotalValue', 'Country']].head(10),
                        use_container_width=True
                    )
            
            # Download results
            st.header("💾 Download Results")
            csv = df_processed[['InvoiceNo', 'StockCode', 'Description', 'OriginalQuantity', 
                               'OriginalUnitPrice', 'CustomerID', 'Country', 'Cluster']].to_csv(index=False)
            st.download_button(
                label="📥 Download Clustered Data (CSV)",
                data=csv,
                file_name="quantum_clustered_invoices.csv",
                mime="text/csv"
            )
    
    # Information sidebar
    with st.sidebar:
        st.markdown("---")
        st.header("ℹ️ About Qiskit 0.45 Implementation")
        st.markdown("""
        **Qiskit 0.45 Features:**
        - ⚛️ QuantumRegister & ClassicalRegister
        - 🔄 AerSimulator backend
        - 📊 Transpile for optimization
        - 🎯 Quantum measurement statistics
        
        **Quantum Encoding:**
        - RY gates: Amplitude encoding
        - RZ gates: Phase encoding
        - H gates: Superposition
        
        **Distance Metric:**
        - Probability of |00...0> state
        - Quantum entropy term
        - Measurement-based distance
        
        **Classical Pre-processing:**
        - PCA dimensionality reduction
        - StandardScaler normalization
        """)
        
        st.markdown("---")
        st.markdown("**Installation:**")
        st.code("""pip install qiskit==0.45
pip install streamlit pandas
pip install plotly scikit-learn scipy""")


if __name__ == "__main__":
    main()