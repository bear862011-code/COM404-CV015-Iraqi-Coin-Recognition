from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

def build_model():
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3, weights="distance"))
