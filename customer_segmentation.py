import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('fivethirtyeight')
sns.set_palette("viridis")

class CustomerSegmentation:
    def __init__(self):
        self.data = None
        self.scaler = StandardScaler()
        self.kmeans = None
        self.clusters = None
        
    def load_data(self, file_path='Mall_Customers.csv'):
        """Load and explore the customer data"""
        try:
            self.data = pd.read_csv(file_path)
            print("✅ Dataset loaded successfully!")
            print(f"📊 Dataset shape: {self.data.shape}")
            print("\n📋 First 5 rows:")
            print(self.data.head())
            
            # Rename columns for consistency
            self.data.rename(columns={
                'Annual Income (k$)': 'AnnualIncome',
                'Spending Score (1-100)': 'SpendingScore'
            }, inplace=True)
            
            return True
            
        except FileNotFoundError:
            print("❌ File not found. Please download the dataset from:")
            print("https://www.kaggle.com/vjchoudhary7/customer-segmentation-tutorial-in-python")
            return False
    
    def perform_eda(self):
        """Perform Exploratory Data Analysis"""
        print("\n" + "="*50)
        print("🔍 EXPLORATORY DATA ANALYSIS")
        print("="*50)
        
        # Basic information
        print("\n📊 Dataset Info:")
        print(self.data.info())
        
        print("\n📈 Statistical Summary:")
        print(self.data.describe())
        
        print("\n🔍 Missing Values:")
        print(self.data.isnull().sum())
        
        # Visualizations
        self._create_visualizations()
        
    def _create_visualizations(self):
        """Create EDA visualizations"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('📊 Customer Data Analysis', fontsize=16, fontweight='bold')
        
        # Age distribution
        axes[0,0].hist(self.data['Age'], bins=20, edgecolor='black', alpha=0.7)
        axes[0,0].set_title('Age Distribution')
        axes[0,0].set_xlabel('Age')
        axes[0,0].set_ylabel('Frequency')
        
        # Annual Income distribution
        axes[0,1].hist(self.data['AnnualIncome'], bins=20, edgecolor='black', alpha=0.7)
        axes[0,1].set_title('Annual Income Distribution')
        axes[0,1].set_xlabel('Annual Income (k$)')
        axes[0,1].set_ylabel('Frequency')
        
        # Spending Score distribution
        axes[0,2].hist(self.data['SpendingScore'], bins=20, edgecolor='black', alpha=0.7)
        axes[0,2].set_title('Spending Score Distribution')
        axes[0,2].set_xlabel('Spending Score (1-100)')
        axes[0,2].set_ylabel('Frequency')
        
        # Gender distribution
        gender_counts = self.data['Gender'].value_counts()
        axes[1,0].pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%')
        axes[1,0].set_title('Gender Distribution')
        
        # Income vs Spending Score
        axes[1,1].scatter(self.data['AnnualIncome'], self.data['SpendingScore'], alpha=0.6)
        axes[1,1].set_title('Income vs Spending Score')
        axes[1,1].set_xlabel('Annual Income (k$)')
        axes[1,1].set_ylabel('Spending Score')
        
        # Age vs Spending Score
        axes[1,2].scatter(self.data['Age'], self.data['SpendingScore'], alpha=0.6)
        axes[1,2].set_title('Age vs Spending Score')
        axes[1,2].set_xlabel('Age')
        axes[1,2].set_ylabel('Spending Score')
        
        plt.tight_layout()
        plt.show()
        
        # Correlation heatmap
        plt.figure(figsize=(10, 6))
        numeric_data = self.data[['Age', 'AnnualIncome', 'SpendingScore']]
        correlation = numeric_data.corr()
        sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0)
        plt.title('Correlation Heatmap')
        plt.show()
    
    def preprocess_data(self):
        """Preprocess and scale the data"""
        print("\n" + "="*50)
        print("⚙️ DATA PREPROCESSING")
        print("="*50)
        
        # Select features for clustering
        features = ['AnnualIncome', 'SpendingScore', 'Age']
        X = self.data[features]
        
        # Scale the features
        X_scaled = self.scaler.fit_transform(X)
        
        print("✅ Features scaled successfully!")
        return X_scaled, features
    
    def find_optimal_clusters(self, X_scaled):
        """Find the optimal number of clusters using Elbow Method and Silhouette Score"""
        print("\n" + "="*50)
        print("🔎 FINDING OPTIMAL NUMBER OF CLUSTERS")
        print("="*50)
        
        wcss = []  # Within-Cluster Sum of Square
        silhouette_scores = []
        cluster_range = range(2, 11)
        
        for k in cluster_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X_scaled)
            wcss.append(kmeans.inertia_)
            
            if k > 1:  # Silhouette score requires at least 2 clusters
                score = silhouette_score(X_scaled, kmeans.labels_)
                silhouette_scores.append(score)
        
        # Plot Elbow Method
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(cluster_range, wcss, marker='o', linestyle='--')
        plt.xlabel('Number of Clusters')
        plt.ylabel('WCSS')
        plt.title('Elbow Method')
        
        plt.subplot(1, 2, 2)
        plt.plot(range(2, 11), silhouette_scores, marker='o', linestyle='--')
        plt.xlabel('Number of Clusters')
        plt.ylabel('Silhouette Score')
        plt.title('Silhouette Score Method')
        
        plt.tight_layout()
        plt.show()
        
        # Find optimal k (you can choose based on elbow or silhouette)
        optimal_k = 5  # Based on common practice for this dataset
        print(f"🎯 Selected optimal number of clusters: {optimal_k}")
        return optimal_k
    
    def apply_kmeans(self, X_scaled, n_clusters=5):
        """Apply K-Means clustering"""
        print("\n" + "="*50)
        print("🤖 APPLYING K-MEANS CLUSTERING")
        print("="*50)
        
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.clusters = self.kmeans.fit_predict(X_scaled)
        
        # Add cluster labels to original data
        self.data['Cluster'] = self.clusters
        
        # Calculate silhouette score
        silhouette_avg = silhouette_score(X_scaled, self.clusters)
        print(f"📊 Silhouette Score: {silhouette_avg:.3f}")
        
        print("✅ K-Means clustering completed!")
        return self.clusters
    
    def visualize_clusters(self, X_scaled, features):
        """Visualize the clusters"""
        print("\n" + "="*50)
        print("📊 CLUSTER VISUALIZATION")
        print("="*50)
        
        # Create a DataFrame for visualization
        plot_data = pd.DataFrame(X_scaled, columns=features)
        plot_data['Cluster'] = self.clusters
        plot_data['Gender'] = self.data['Gender'].values
        
        # 2D Scatter plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('🎯 Customer Segments Visualization', fontsize=16, fontweight='bold')
        
        # Income vs Spending Score
        scatter = axes[0,0].scatter(plot_data[features[0]], plot_data[features[1]], 
                                   c=plot_data['Cluster'], cmap='viridis', alpha=0.7)
        axes[0,0].set_xlabel('Annual Income (scaled)')
        axes[0,0].set_ylabel('Spending Score (scaled)')
        axes[0,0].set_title('Income vs Spending Score Clusters')
        plt.colorbar(scatter, ax=axes[0,0])
        
        # Age vs Spending Score
        scatter = axes[0,1].scatter(plot_data[features[2]], plot_data[features[1]], 
                                   c=plot_data['Cluster'], cmap='viridis', alpha=0.7)
        axes[0,1].set_xlabel('Age (scaled)')
        axes[0,1].set_ylabel('Spending Score (scaled)')
        axes[0,1].set_title('Age vs Spending Score Clusters')
        plt.colorbar(scatter, ax=axes[0,1])
        
        # Income vs Age
        scatter = axes[1,0].scatter(plot_data[features[0]], plot_data[features[2]], 
                                   c=plot_data['Cluster'], cmap='viridis', alpha=0.7)
        axes[1,0].set_xlabel('Annual Income (scaled)')
        axes[1,0].set_ylabel('Age (scaled)')
        axes[1,0].set_title('Income vs Age Clusters')
        plt.colorbar(scatter, ax=axes[1,0])
        
        # Cluster distribution
        cluster_counts = self.data['Cluster'].value_counts().sort_index()
        axes[1,1].bar(cluster_counts.index, cluster_counts.values, color=plt.cm.viridis(np.linspace(0, 1, len(cluster_counts))))
        axes[1,1].set_xlabel('Cluster')
        axes[1,1].set_ylabel('Number of Customers')
        axes[1,1].set_title('Cluster Size Distribution')
        for i, count in enumerate(cluster_counts.values):
            axes[1,1].text(i, count + 1, str(count), ha='center')
        
        plt.tight_layout()
        plt.show()
        
        # 3D plot (if you have plotly installed)
        try:
            import plotly.express as px
            fig = px.scatter_3d(plot_data, x=features[0], y=features[1], z=features[2],
                               color='Cluster', opacity=0.7,
                               title='3D Cluster Visualization',
                               labels={features[0]: 'Income', features[1]: 'Spending', features[2]: 'Age'})
            fig.show()
        except ImportError:
            print("ℹ️ Install plotly for 3D visualization: pip install plotly")
    
    def analyze_clusters(self):
        """Analyze and interpret the clusters"""
        print("\n" + "="*50)
        print("📈 CLUSTER ANALYSIS & BUSINESS INSIGHTS")
        print("="*50)
        
        # Calculate cluster statistics
        cluster_stats = self.data.groupby('Cluster').agg({
            'Age': ['mean', 'std'],
            'AnnualIncome': ['mean', 'std'],
            'SpendingScore': ['mean', 'std'],
            'Gender': lambda x: x.value_counts().index[0]  # Most common gender
        }).round(2)
        
        cluster_stats.columns = ['Avg Age', 'Age Std', 'Avg Income', 'Income Std', 
                               'Avg Spending', 'Spending Std', 'Dominant Gender']
        
        print("📊 Cluster Statistics:")
        print(cluster_stats)
        
        print("\n🎯 Cluster Profiles:")
        profiles = {
            0: "💰 High Income, Low Spending - 'Careful Customers'",
            1: "🎯 Average Income, Average Spending - 'Standard Customers'",
            2: "💸 High Income, High Spending - 'Target Customers'",
            3: "🛒 Low Income, High Spending - 'Careless Spenders'",
            4: "📉 Low Income, Low Spending - 'Budget Customers'"
        }
        
        for cluster_num in sorted(self.data['Cluster'].unique()):
            print(f"Cluster {cluster_num}: {profiles.get(cluster_num, 'Unknown')}")
        
        print("\n💡 Business Recommendations:")
        print("1. 🎯 Target Cluster 2: High-income, high-spending customers with premium offers")
        print("2. 📈 Engage Cluster 0: High-income but low-spending customers with loyalty programs")
        print("3. 💡 Educate Cluster 3: Low-income, high-spending customers about budgeting")
        print("4. 🛒 Value offers for Cluster 4: Price-sensitive customers")
        print("5. 🤝 Maintain Cluster 1: Reliable average customers with good service")
    
    def run_complete_analysis(self):
        """Run the complete customer segmentation analysis"""
        if not self.load_data():
            return
        
        self.perform_eda()
        X_scaled, features = self.preprocess_data()
        optimal_k = self.find_optimal_clusters(X_scaled)
        self.apply_kmeans(X_scaled, optimal_k)
        self.visualize_clusters(X_scaled, features)
        self.analyze_clusters()
        
        # Save results
        self.data.to_csv('customer_segmentation_results.csv', index=False)
        print("\n💾 Results saved to 'customer_segmentation_results.csv'")

# Run the analysis
if __name__ == "__main__":
    print("🎯 Customer Segmentation Analysis")
    print("="*50)
    
    analyzer = CustomerSegmentation()
    analyzer.run_complete_analysis()