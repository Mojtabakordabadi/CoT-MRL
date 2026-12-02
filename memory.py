
# cotmrl/memory.py

from dataclasses import dataclass, field
from collections import deque
from typing import Optional
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


@dataclass
class MemoryConfig:
    model_name: str = "all-MiniLM-L6-v2"
    n_clusters: int = 20
    recluster_interval: int = 50
    warmup_steps: int = 100
    history_size: int = 200
    max_representatives: int = 20
@dataclass
class ClusterStats:
    centroid: np.ndarray = field(
        default_factory=lambda: np.array([])
    )
    success_count: int = 0
    failure_count: int = 0
    strategy_counts: dict = field(default_factory=dict)
    intra_distances: list = field(default_factory=list)
    representatives: list = field(default_factory=list)
    max_representatives: int = 20

    @property
    def total(self):
        return self.success_count + self.failure_count
    @property
    def success_rate(self):
        return self.success_count / max(self.total, 1)
    @property
    def failure_rate(self):
        return self.failure_count / max(self.total, 1)
    @property
    def intra_cluster_spread(self) -> float:
        if len(self.intra_distances) < 2:
            return 0.0
        return float(np.mean(self.intra_distances))
    def update_centroid(self, new_emb: np.ndarray):
        if len(self.centroid) == 0:
            self.centroid = new_emb.copy()
        else:
            alpha = 0.1
            self.centroid = (
                (1 - alpha) * self.centroid
                + alpha * new_emb
            )
    def update_intra_distance(self, new_emb: np.ndarray):
        if len(self.centroid) > 0:
            dist = float(
                np.linalg.norm(new_emb - self.centroid)
            )
            self.intra_distances.append(dist)

            if len(self.intra_distances) > 200:
                self.intra_distances.pop(0)

    def add_representative(self,emb,cot_text,is_correct ):
        if len(self.representatives) >= self.max_representatives:
            self.representatives.pop(0)
        self.representatives.append((emb, cot_text, is_correct))


class CoTAwareMemory:
    def __init__(self,config: Optional[MemoryConfig] = None, encoder=None ):
        self.config = config or MemoryConfig()
        self.encoder = encoder or SentenceTransformer(
            self.config.model_name
        )
        self.dim = (
            self.encoder.get_sentence_embedding_dimension()
        )
        self.n_clusters = self.config.n_clusters
        self.recluster_interval = (
            self.config.recluster_interval
        )
        self.warmup_steps = self.config.warmup_steps
        self.step_count = 0
        self.all_embeddings = []
        self.all_records = []
        self.clusters = []
        self.cluster_assignments = []
        self.centroid_index = None
        self.novelty_history = deque(maxlen=self.config.history_size)
    def encode(self, question: str, cot: str) -> np.ndarray:
        combined = (f"Question: {question} Reasoning: {cot}" )
        return self.encoder.encode(combined,convert_to_numpy=True).astype(np.float32)
    def insert( self,question: str, cot: str,answer: str, is_correct: bool):
        emb = self.encode(question, cot)
        self.all_embeddings.append(emb)
        self.all_records.append({"q": question,"cot": cot,"answer": answer, "correct": is_correct })
        self.step_count += 1
        min_bootstrap = max( self.n_clusters * 2, 20 )
        if ( not self.clusters and len(self.all_embeddings) >= min_bootstrap  ):
            self._recluster()
            return

        if self.clusters:
            cluster_id = self._find_nearest_cluster(emb)
            self.cluster_assignments.append(cluster_id)
            cluster = self.clusters[cluster_id]
            if len(cluster.centroid) > 0:
                dist = float( np.linalg.norm(emb - cluster.centroid))
                self.novelty_history.append(dist)
            cluster.update_intra_distance(emb)
            cluster.update_centroid(emb)
            if is_correct:
                cluster.success_count += 1
            else:
                cluster.failure_count += 1

            cluster.add_representative(emb,cot,is_correct)
        else:
            self.cluster_assignments.append(-1)

        if (self.clusters and self.step_count % self.recluster_interval == 0 and len(self.all_embeddings) >= self.n_clusters * 2):
            self._recluster()
    def _recluster(self):
        embeddings = np.stack(self.all_embeddings)
        k = min( self.n_clusters,len(embeddings) // 2)
        if k < 1:
            return
        kmeans = faiss.Kmeans( self.dim, k,niter=20, verbose=False, gpu=False )
        kmeans.train(embeddings)
        _, assignments = kmeans.index.search( embeddings, 1)
        assignments = assignments.flatten()
        new_clusters = []
        for i in range(k):
            cluster = ClusterStats(max_representatives=(self.config.max_representatives))
            cluster.centroid = (kmeans.centroids[i].copy() )
            new_clusters.append(cluster)
        for emb, record, cid in zip(
            self.all_embeddings,
            self.all_records,
            assignments
        ):
            cluster = new_clusters[cid]
            if record["correct"]:
                cluster.success_count += 1
            else:
                cluster.failure_count += 1
            cluster.update_intra_distance(emb)
            cluster.add_representative(emb,record["cot"],record["correct"])
        self.clusters = new_clusters
        self.cluster_assignments = list(assignments)
        centroids = np.stack([cluster.centroid  for cluster in self.clusters  ])
        self.centroid_index = faiss.IndexFlatL2( self.dim  )
        self.centroid_index.add(centroids)
    def _find_nearest_cluster(self, emb: np.ndarray ) -> int:
        if ( self.centroid_index is None  or self.centroid_index.ntotal == 0 ):       
            return 0
        _, idx = self.centroid_index.search(emb.reshape(1, -1), 1)
        return int(idx[0][0])
    def compute_reward_components(self, question: str, cot: str ) -> dict:
        if (self.step_count < self.warmup_steps or not self.clusters ):
            return {
                "bc": 0.0,
                "bs": 0.0,
                "be": 0.0,
                "nov": 0.0,
                "valid": False
            }
        emb = self.encode(question, cot)
        cluster_id = self._find_nearest_cluster(emb)
        cluster = self.clusters[cluster_id]
        bc = float(cluster.failure_rate)
        bs = float(cluster.success_rate)
        raw_spread = cluster.intra_cluster_spread

        all_spreads = [c.intra_cluster_spread  for c in self.clusters    if c.total > 0 ]
        max_spread = (max(all_spreads) if all_spreads       else 1.0  )
        be = float( raw_spread / (max_spread + 1e-8) )
        nov = self._compute_novelty_readonly( emb, cluster )
        return {
            "bc": bc,
            "bs": bs,
            "be": be,
            "nov": nov,
            "valid": True
        }
    def _compute_novelty_readonly(self,emb: np.ndarray, cluster: ClusterStats ) -> float:
        if not cluster.representatives:
            return 1.0

        rep_embs = np.stack([ r[0]  for r in cluster.representatives  ])
        centroid = np.mean(rep_embs, axis=0)
        dist = float( np.linalg.norm(emb - centroid))
        if not self.novelty_history:
            return 0.5
        min_d = min(self.novelty_history)
        max_d = max(self.novelty_history)
        if max_d == min_d:
            return 0.5
        nov = ((dist - min_d) / (max_d - min_d + 1e-8))
        return float(min(max(nov, 0.0), 1.0))
    @property
    def is_warmed_up(self):
        return self.step_count >= self.warmup_steps
