"""GPP（Yang ら 2024）：Change を点、関係を線にしたグラフのモデルで、その日の Change を並べる（design.md §9.4）。

モデルの構造・損失・学習の設定は元の論文と公開コードに合わせ、部品は PyTorch Geometric の AttentiveFP を使う
（公開コードは写していない）。1 日を 1 つのグラフにし、学習の正解は レビューされる ＝ 4・されない ＝ 0。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import AttentiveFP

from analysis.preliminary.baseline_comparison import constants as C
from analysis.preliminary.baseline_comparison.data import ReleaseTrain
from analysis.preliminary.baseline_comparison.models import ReleaseModel
from analysis.preliminary.baseline_comparison.relations import Relations, day_start
from src.model import set_transformer as st

logger = logging.getLogger(__name__)


class NodeScorer(AttentiveFP):
    """AttentiveFP の部品で、点（Change）ごとに点数を 1 つ出すモデル。

    AttentiveFP は最後にグラフ全体を 1 つにまとめて 1 つの値を出す。GPP はまとめずに、同じ線の上でもう一度
    周りの点の情報を集め（num_timesteps 回）、点ごとに値を出す。
    """

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        def drop(v):
            return F.dropout(v, p=self.dropout, training=self.training)

        state = F.leaky_relu(self.lin1(x))
        state = F.relu(self.gru(drop(F.elu(self.gate_conv(state, edge_index, edge_attr))), state))
        for conv, gru in zip(self.atom_convs, self.atom_grus):
            state = F.relu(gru(drop(F.elu(conv(state, edge_index))), state))
        out = state
        for _ in range(self.num_timesteps):
            out = F.relu(self.mol_gru(drop(F.elu(self.mol_conv((state, out), edge_index))), out))
        return self.lin2(drop(out)).squeeze(-1)


def listnet_loss(relevance: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
    """ListNet：正解の点数の softmax と、出力の softmax の交差エントロピー（1 日分）。"""
    return -(F.softmax(relevance, dim=0) * F.log_softmax(score, dim=0)).sum()


@dataclass
class Prepared:
    """その版の全 seed で共通の準備。学習の区間だけから作る。"""
    scaler: st.Scaler
    relations: Relations
    threshold: float            # 「よく組む」のしきい値 T
    k: int                      # 正例とする件数 K
    x: list[np.ndarray]         # 日ごとの標準化した特徴量（float32）
    y: list[np.ndarray]         # 日ごとの学習の正解（4／0）
    edges: list[np.ndarray]     # 日ごとの線


def relevance_of(labels) -> np.ndarray:
    """学習の正解：レビューされる ＝ 4、されない ＝ 0（評価は 1／0 のまま）。"""
    return np.asarray(labels, dtype=np.float32) * C.MODEL_PARAMS["gpp"]["relevance"]


def prepare(train: ReleaseTrain, relations: Relations) -> Prepared:
    threshold = relations.pair_threshold(train.end)
    k = max(1, int(np.floor(2 * relations.submitted_per_day(train.end) + 0.5)))        # 平均の 2 倍を四捨五入
    scaler = st.Scaler.fit(train.sets, train.feats.shape[1])
    x = [scaler.transform(np.asarray(s.feats, dtype=np.float64)).astype(np.float32) for s in train.sets]
    edges = [relations.edges(s.ids, day_start(s.t), threshold) for s in train.sets]
    n = [e.shape[1] for e in edges]
    logger.info(f"GPP の準備：{len(x)} 日・線は 1 日に平均 {np.mean(n):,.0f} 本（最大 {max(n):,} 本）・T = {threshold:.3f}・K = {k}")
    return Prepared(scaler=scaler, relations=relations, threshold=threshold, k=k, x=x,
                    y=[relevance_of(s.labels) for s in train.sets], edges=edges)


class GppModel(ReleaseModel):
    name = "gpp"

    def __init__(self, prepared: Prepared, device: torch.device | None = None):
        self.p = prepared
        self.rule_k = prepared.k
        self.device = device or st.resolve_device()

    def _net(self) -> NodeScorer:
        q = C.MODEL_PARAMS["gpp"]
        return NodeScorer(in_channels=self.p.scaler.feature_dim, hidden_channels=q["hidden_channels"], out_channels=1,
                          edge_dim=1, num_layers=q["num_layers"], num_timesteps=q["num_timesteps"],
                          dropout=q["dropout"]).to(self.device)

    def _run(self, x: np.ndarray, edges: np.ndarray) -> torch.Tensor:
        e = torch.from_numpy(edges.astype(np.int64)).to(self.device)
        return self.net(torch.from_numpy(x).to(self.device), e, torch.ones(e.shape[1], 1, device=self.device))

    def fit(self, train: ReleaseTrain, seed: int, n_jobs: int) -> "GppModel":
        q = C.MODEL_PARAMS["gpp"]
        torch.manual_seed(seed)
        self.net = self._net()
        opt = torch.optim.Adam(self.net.parameters(), lr=q["lr"], weight_decay=q["weight_decay"])
        self.net.train()
        self.losses = []
        for epoch in range(q["epochs"]):                      # 日の順のまま（元の公開コードも並べ替えない）
            total = torch.zeros((), device=self.device)
            for i in range(len(self.p.x)):
                opt.zero_grad()
                loss = listnet_loss(torch.from_numpy(self.p.y[i]).to(self.device), self._run(self.p.x[i], self.p.edges[i]))
                loss.backward()
                opt.step()
                total += loss.detach()
                if i % 200 == 199:
                    st.release_device_cache(self.device)
            mean = float(total) / len(self.p.x)
            if not np.isfinite(mean) or not all(torch.isfinite(v).all() for v in self.net.state_dict().values()):
                raise FloatingPointError(f"エポック {epoch} で損失か重みが NaN・無限大になりました")
            self.losses.append(mean)
            logger.info(f"GPP seed {seed}：エポック {epoch + 1}/{q['epochs']}・損失の平均 {mean:.4f}")
        self.net.eval()
        return self

    @torch.no_grad()
    def score(self, day_set) -> np.ndarray:
        x = self.p.scaler.transform(np.asarray(day_set.feats, dtype=np.float64)).astype(np.float32)
        edges = self.p.relations.edges(day_set.ids, day_start(day_set.t), self.p.threshold)
        return self._run(x, edges).cpu().numpy().astype(float)

    def save(self, stem: Path) -> None:
        torch.save({"state_dict": {k: v.cpu() for k, v in self.net.state_dict().items()},
                    "mean": np.asarray(self.p.scaler.mean).tolist(), "std": np.asarray(self.p.scaler.std).tolist(),
                    "pair_threshold": self.p.threshold, "k": self.p.k, "params": C.MODEL_PARAMS["gpp"]},
                   stem.with_name(stem.name + "_gpp.pt"))

    def info(self) -> dict:
        return {"k": self.p.k, "pair_threshold": self.p.threshold, "losses": self.losses, "device": str(self.device)}
