"""Training-only item graphs and batch augmentation for DCRec."""

import numpy as np
import scipy.sparse as sp
import torch


def _torch_sparse(matrix, device=None):
    matrix = matrix.tocsr()
    matrix.sort_indices()
    entries = matrix.tocoo()
    indices = np.stack((entries.row, entries.col)).astype(np.int64, copy=False)
    return torch.sparse_coo_tensor(
        torch.from_numpy(indices), torch.from_numpy(entries.data), matrix.shape,
        device=device, is_coalesced=True,
    )


def _propagation_graph(adjacency, device=None):
    adjacency = adjacency + sp.eye(adjacency.shape[0], dtype=np.float32, format="csr")
    inv_sqrt_degree = np.asarray(adjacency.sum(axis=1)).ravel() ** -0.5
    scale = sp.diags(inv_sqrt_degree, format="csr")
    return _torch_sparse(scale @ adjacency @ scale, device)


def _neighbor_mean(adjacency, device):
    adjacency.data.fill(1)
    sizes = np.asarray(adjacency.sum(axis=1)).ravel()
    scale = sp.diags(1 / np.maximum(sizes, 1), format="csr")
    return _torch_sparse(scale @ adjacency, device)


class DCRecGraphs:
    def __init__(self, train, user_count, item_count, topk):
        self.shape = (item_count, item_count)
        transitions = {}
        ordered = train.sort_values(["user_id", "time"], kind="stable")
        for user, history in ordered.groupby("user_id", sort=False):
            items = history["item_id"].to_numpy(dtype=np.int64)
            left, right = items[:-1], items[1:]
            distinct = left != right
            left, right = left[distinct], right[distinct]
            transitions[user] = np.unique(
                np.concatenate((left * item_count + right, right * item_count + left))
            )

        keys, counts = np.unique(
            np.concatenate(list(transitions.values())), return_counts=True,
        )
        self.rows, self.cols = np.divmod(keys, item_count)
        self.counts = counts.astype(np.float32)
        self.user_edges = {
            user: np.searchsorted(keys, edges) for user, edges in transitions.items()
        }
        self.transition = sp.csr_matrix((self.counts, (self.rows, self.cols)), shape=self.shape)
        self.transition_graph = _propagation_graph(self.transition)
        self.collaborative_graph = self._collaborative(train, user_count, topk)

    def _collaborative(self, train, user_count, topk):
        interactions = sp.csr_matrix(
            (np.ones(len(train), dtype=np.float32), (train["user_id"], train["item_id"])),
            shape=(user_count, self.shape[0]),
        )
        interactions.data.fill(1)
        counts = (interactions.T @ interactions).tocsr()
        counts.setdiag(0)
        counts.eliminate_zeros()

        rows, cols, weights = [], [], []
        for item, (start, end) in enumerate(zip(counts.indptr[:-1], counts.indptr[1:])):
            neighbors = counts.indices[start:end]
            frequency = counts.data[start:end]
            # Break equal-frequency ties by item ID so graph construction is repeatable.
            keep = np.lexsort((neighbors, -frequency))[:topk]
            rows.extend([item] * len(keep))
            cols.extend(neighbors[keep])
            weights.extend(frequency[keep])
        adjacency = sp.csr_matrix((weights, (rows, cols)), shape=self.shape, dtype=np.float32)
        return _propagation_graph(adjacency)

    def batch_context(self, users, anchors, device):
        """Remove the users' transition edges and build the two mean readouts."""
        removed = np.concatenate([self.user_edges[user] for user in np.unique(users)])
        keep = np.ones(len(self.counts), dtype=bool)
        keep[removed] = False
        augmented = sp.csr_matrix(
            (self.counts[keep], (self.rows[keep], self.cols[keep])), shape=self.shape,
        )
        outer = augmented[anchors]
        inner = self.transition[anchors] - outer
        return (
            _propagation_graph(augmented, device),
            _neighbor_mean(inner, device),
            _neighbor_mean(outer, device),
        )
