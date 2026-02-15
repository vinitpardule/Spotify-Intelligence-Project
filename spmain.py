import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Load dataset
df = pd.read_csv("D:\minor project\spotify dataset.csv")
df.dropna(inplace=True)

features = [
    'danceability',
    'energy',
    'loudness',
    'speechiness',
    'acousticness',
    'instrumentalness',
    'liveness',
    'valence',
    'tempo',
    'duration_ms'
]

X = df[features]

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Model
kmeans = KMeans(n_clusters=5, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Example: Recommend songs similar to given indexing 
index_number = 22  # change this number for changing selected song (this is only for select song by user randomly)
song_name = df.iloc[index_number]['track_name']
song_cluster = df.iloc[index_number]['Cluster']


recommended_songs = df[df['Cluster'] == song_cluster]['track_name'].head(10)

print("Song Selected:", song_name)
print("\nRecommended Songs:")
print(recommended_songs)
