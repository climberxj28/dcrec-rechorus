"""Debiased Contrastive Learning for Sequential Recommendation (WWW 2023)."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models.BaseModel import SequentialModel
from utils.dcrec_graph import DCRecGraphs


class DCRec(SequentialModel):
    reader = "SeqReader"
    runner = "BaseRunner"
    extra_log_args = [
        "emb_size", "num_layers", "num_heads", "dropout", "history_max",
        "graph_topk", "cl_temp", "cl_weight", "kl_weight", "conformity_mean",
    ]

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument("--emb_size", type=int, default=64, help="Item embedding dimension.")
        parser.add_argument("--num_layers", type=int, default=2, help="Transformer depth.")
        parser.add_argument("--num_heads", type=int, default=2, help="Transformer heads.")
        parser.add_argument("--graph_topk", type=int, default=4, help="Co-interaction neighbors per item.")
        parser.add_argument("--cl_temp", type=float, default=1.0, help="Contrastive temperature.")
        parser.add_argument("--cl_weight", type=float, default=0.005, help="Contrastive loss coefficient.")
        parser.add_argument("--kl_weight", type=float, default=0.01, help="Conformity KL coefficient.")
        parser.add_argument("--conformity_mean", type=float, default=0.5, help="Target mean conformity.")
        return SequentialModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        if args.history_max < 1 or args.num_layers < 1 or args.graph_topk < 1:
            raise ValueError("DCRec requires positive history_max, num_layers and graph_topk.")
        if args.emb_size < 1 or args.num_heads < 1 or args.emb_size % args.num_heads:
            raise ValueError("DCRec emb_size must be divisible by a positive num_heads.")
        if args.cl_temp <= 0 or min(args.cl_weight, args.kl_weight) < 0:
            raise ValueError("DCRec requires positive cl_temp and nonnegative loss coefficients.")
        if not 0 < args.conformity_mean < 1:
            raise ValueError("DCRec conformity_mean must be between 0 and 1.")

        self.cl_temp = args.cl_temp
        self.cl_weight = args.cl_weight
        self.kl_weight = args.kl_weight
        self.conformity_mean = args.conformity_mean
        self.embeddings = nn.Embedding(self.item_num, args.emb_size, padding_idx=0)
        self.positions = nn.Embedding(args.history_max, args.emb_size)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=args.emb_size, nhead=args.num_heads, dim_feedforward=4 * args.emb_size,
            activation="gelu", dropout=args.dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=args.num_layers, enable_nested_tensor=False,
        )
        self.input_norm = nn.LayerNorm(args.emb_size)
        self.graph_norm = nn.LayerNorm(args.emb_size)
        self.embedding_dropout = nn.Dropout(args.dropout)
        self.view_projection = nn.Linear(args.emb_size, args.emb_size, bias=False)
        self.view_attention = nn.Linear(args.emb_size, 1, bias=False)
        self.apply(self.init_weights)
        with torch.no_grad():
            self.embeddings.weight[0].zero_()

        self.graphs = DCRecGraphs(
            corpus.data_df["train"], self.user_num, self.item_num, args.graph_topk,
        )
        self.register_buffer("transition_graph", self.graphs.transition_graph, persistent=False)
        self.register_buffer("collaborative_graph", self.graphs.collaborative_graph, persistent=False)

    class Dataset(SequentialModel.Dataset):
        def __init__(self, model, corpus, phase):
            super().__init__(model, corpus, phase)
            if phase == "train":
                # Full-catalog cross entropy only needs the positive item from ReChorus.
                self.data["neg_items"] = np.empty((len(self), 0), dtype=np.int64)

        def actions_before_epoch(self):
            pass

    def _encode_history(self, history, lengths):
        positions = torch.arange(history.size(1), device=history.device)
        inputs = self.input_norm(self.embeddings(history) + self.positions(positions))
        # Each sequence is already truncated before its prediction target.
        encoded = self.encoder(self.embedding_dropout(inputs), src_key_padding_mask=history.eq(0))
        rows = torch.arange(history.size(0), device=history.device)
        return encoded[rows, lengths - 1], history[rows, lengths - 1]

    def _graph_view(self, graph, items):
        first = torch.sparse.mm(graph, items)
        second = torch.sparse.mm(graph, first)
        return self.graph_norm(items + (items + first + second) / 3)

    def _fused_views(self, batch):
        sequence, anchors = self._encode_history(batch["history_items"], batch["lengths"])
        items = self.embedding_dropout(self.embeddings.weight)
        transition = self._graph_view(self.transition_graph, items)
        collaborative = self._graph_view(self.collaborative_graph, items)
        views = torch.stack((sequence, transition[anchors], collaborative[anchors]), dim=1)
        attention = self.view_attention(self.view_projection(views)).softmax(dim=1)
        return (views * attention).sum(dim=1), sequence, anchors, items, transition, collaborative

    def _conformity(self, batch, anchors, items, transition):
        users_cpu = batch["user_id"].detach().cpu().numpy()
        anchors_cpu = anchors.detach().cpu().numpy()
        augmented, inner, outer = self.graphs.batch_context(users_cpu, anchors_cpu, items.device)
        original = transition[anchors]
        perturbed = self._graph_view(augmented, items)[anchors]
        inner_mean = torch.sparse.mm(inner, transition)
        outer_mean = torch.sparse.mm(outer, transition)
        signals = (
            F.cosine_similarity(original, perturbed)
            + F.cosine_similarity(original, outer_mean)
            + F.cosine_similarity(inner_mean, outer_mean)
        ).div(3).sigmoid()

        shifted = signals - signals.min()
        spread = shifted.max()
        scaled = shifted / spread.clamp_min(1e-6)
        scaled = scaled * self.conformity_mean / scaled.mean().clamp_min(1e-6)
        use_adaptive = (spread > 1e-6) & (batch["lengths"] > 1)
        return torch.where(use_adaptive, scaled.clamp(0, 1), self.conformity_mean)

    def _contrastive_loss(self, anchors, catalog, item_ids):
        logits = F.normalize(anchors, dim=-1) @ F.normalize(catalog[1:], dim=-1).T
        return F.cross_entropy(logits / self.cl_temp, item_ids - 1, reduction="none")

    def _conformity_kl(self, weights):
        expected = (torch.randn_like(weights) * 0.1 + self.conformity_mean).clamp_min(1e-6)
        observed = weights.clamp_min(1e-6).sort().values
        expected = expected.sort().values
        return F.kl_div(
            (observed / observed.sum()).log(), expected / expected.sum(), reduction="sum",
        )

    @torch.no_grad()
    def inference(self, batch):
        fused, *_ = self._fused_views(batch)
        candidates = self.embeddings(batch["item_id"])
        return {"prediction": torch.bmm(candidates, fused.unsqueeze(-1)).squeeze(-1)}

    def forward(self, batch):
        if not self.training:
            return self.inference(batch)

        fused, sequence, anchors, items, transition, collaborative = self._fused_views(batch)
        labels = batch["item_id"][:, 0] - 1
        logits = fused @ self.embeddings.weight[1:].T
        conformity = self._conformity(batch, anchors, items, transition)
        sequence_cl = self._contrastive_loss(sequence, transition, anchors)
        graph_cl = self._contrastive_loss(transition[anchors], collaborative, anchors)
        return {
            "prediction": logits.gather(1, labels[:, None]),
            "recommendation_loss": F.cross_entropy(logits, labels),
            "contrastive_loss": (conformity * sequence_cl + (1 - conformity) * graph_cl).mean(),
            "conformity_loss": self._conformity_kl(conformity),
        }

    def loss(self, out_dict):
        return (
            out_dict["recommendation_loss"]
            + self.cl_weight * out_dict["contrastive_loss"]
            + self.kl_weight * out_dict["conformity_loss"]
        )
