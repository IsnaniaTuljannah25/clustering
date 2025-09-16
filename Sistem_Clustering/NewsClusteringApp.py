from collections import Counter
import nltk
from nltk.corpus import stopwords
from document_preprocessor import DocumentPreprocessor
from document_clusterer import DocumentClusterer
from clustering_evaluator import ClusteringEvaluator

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import pandas as pd
import string

class NewsClusteringApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Clustering Artikel Berita Online")
        self.root.geometry("800x600")

        self.preprocessor = DocumentPreprocessor()
        self.clusterer = DocumentClusterer()
        self.evaluator = ClusteringEvaluator()

        # Frame untuk pilih file
        self.frame = tk.Frame(self.root)
        self.frame.pack(pady=10)

        self.label = tk.Label(self.frame, text="Pilih File Berita :")
        self.label.pack(side=tk.LEFT)

        self.file_entry = tk.Entry(self.frame, width=40)
        self.file_entry.pack(side=tk.LEFT, padx=5)

        self.browse_button = tk.Button(self.frame, text="Browse", command=self.load_file, bg='#03A9F4', fg='white')
        self.browse_button.pack(side=tk.LEFT)

        # Spinbox jumlah cluster
        self.k_label = tk.Label(self.root, text="Pilih Jumlah Cluster (K):")
        self.k_label.pack()
        self.k_spinbox = ttk.Spinbox(self.root, from_=2, to=10, width=5)
        self.k_spinbox.set(4)
        self.k_spinbox.pack()

        # Tombol clustering
        self.cluster_button = tk.Button(self.root, text="Proses Clustering", command=self.process_clustering, bg='#03A9F4', fg='white')
        self.cluster_button.pack(pady=10)

        # Tabel hasil
        self.tree = ttk.Treeview(self.root, columns=("Article", "Cluster"), show='headings')
        self.tree.heading("Article", text="Hasil Clustering Artikel Berita Online")
        self.tree.heading("Cluster", text="Cluster")
        self.tree.pack(fill=tk.BOTH, expand=True, pady=10)

        # Label evaluasi
        self.dbi_label = tk.Label(self.root, text="")
        self.dbi_label.pack()

        # Tombol wordcloud & frekuensi kata
        self.wordcloud_button = tk.Button(self.root, text="Tampilkan WordCloud", command=self.generate_wordcloud, bg='#03A9F4', fg='white')
        self.wordcloud_button.pack(pady=5)

        self.frequency_button = tk.Button(self.root, text="Tampilkan Frekuensi Kata", command=self.display_word_frequency_per_cluster, bg='#03A9F4', fg='white')
        self.frequency_button.pack(pady=5)

    def load_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not file_path:
            return
        try:
            self.data = pd.read_csv(file_path)
            if 'kalimat' not in self.data.columns:
                messagebox.showerror("Error", "File harus memiliki kolom 'kalimat'")
                return
            self.file_entry.delete(0, tk.END)
            self.file_entry.insert(0, file_path)
            messagebox.showinfo("Sukses", "File berhasil dimuat")
        except Exception as e:
            messagebox.showerror("Error", f"Gagal membaca file: {e}")

    def process_clustering(self):
        if not hasattr(self, 'data'):
            messagebox.showerror("Error", "Silakan pilih file terlebih dahulu")
            return

        self.documents = self.preprocessor.preprocess_documents(self.data['kalimat'].tolist())
        k = int(self.k_spinbox.get())
        self.clusters, medoids, X = self.clusterer.perform_clustering(self.documents, k)

        # Evaluasi dengan DBI
        dbi = self.evaluator.calculate_dbi(self.clusters, X)

        # Tampilkan hasil
        for i in self.tree.get_children():
            self.tree.delete(i)
        for cluster_idx, cluster in enumerate(self.clusters):
            for idx in cluster:
                self.tree.insert("", "end", values=(self.documents[idx], cluster_idx + 1))

        self.dbi_label.config(text=f"Davies-Bouldin Index (DBI): {dbi:.4f}")

    def generate_wordcloud(self):
        if not hasattr(self, 'clusters'):
            messagebox.showerror("Error", "Silakan lakukan clustering terlebih dahulu")
            return
        for cluster_id, cluster in enumerate(self.clusters):
            text = " ".join([self.documents[idx] for idx in cluster])
            wordcloud = WordCloud(width=800, height=400, background_color="white").generate(text)
            plt.figure(figsize=(8, 6))
            plt.imshow(wordcloud, interpolation="bilinear")
            plt.axis("off")
            plt.title(f"WordCloud Cluster {cluster_id + 1}")
            plt.show()

    def display_word_frequency_per_cluster(self):
        if not hasattr(self, 'clusters'):
            messagebox.showerror("Error", "Silakan lakukan clustering terlebih dahulu")
            return
        stop_words = set(stopwords.words('indonesian'))
        for cluster_id, cluster in enumerate(self.clusters):
            cluster_text = " ".join([self.documents[idx] for idx in cluster])
            words = cluster_text.split()
            words = [word for word in words if word not in stop_words]
            word_freq = Counter(words)

            freq_window = tk.Toplevel(self.root)
            freq_window.title(f"Frekuensi Kata Cluster {cluster_id + 1}")
            listbox = tk.Listbox(freq_window, width=50)
            listbox.pack(pady=10)
            for word, freq in word_freq.most_common(10):
                listbox.insert(tk.END, f"{word}: {freq}")

if __name__ == "__main__":
    root = tk.Tk()
    app = NewsClusteringApp(root)
    root.mainloop()
