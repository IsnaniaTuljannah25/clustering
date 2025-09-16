import numpy as np
from sklearn.metrics import davies_bouldin_score

class ClusteringEvaluator:
    @staticmethod
    def calculate_dbi(clusters, data):
        """
        Hitung Davies-Bouldin Index (DBI).
        Semakin kecil nilai DBI → semakin baik kualitas clustering.
        """
        # Membuat label berdasarkan hasil clustering
        labels = np.zeros(len(data), dtype=int)
        for cluster_idx, cluster in enumerate(clusters):
            for idx in cluster:
                labels[idx] = cluster_idx

        # Hitung DBI
        dbi = davies_bouldin_score(data, labels)
        return dbi
