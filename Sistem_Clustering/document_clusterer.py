from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from pyclustering.cluster.kmedoids import kmedoids
from pyclustering.utils.metric import distance_metric, type_metric
import random

class DocumentClusterer:
    def perform_clustering(self, documents, k):
        vectorizer = TfidfVectorizer()
        X = vectorizer.fit_transform(documents).toarray()
        X = normalize(X)

        # Inisialisasi medoid secara random
        initial_medoids = random.sample(range(len(X)), k)
        metric = distance_metric(type_metric.EUCLIDEAN)
        kmedoids_instance = kmedoids(X, initial_medoids, metric=metric)
        kmedoids_instance.process()

        clusters = kmedoids_instance.get_clusters()
        medoids = kmedoids_instance.get_medoids()
        
        return clusters, medoids, X
