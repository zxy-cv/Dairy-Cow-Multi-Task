"""The two query heads and the shared training objective."""

from torch import nn
from torch.nn import functional as F

from .cqie import CrossLayerQueryEnhancement
from .pail import TrainOnlyIdentityPrototypes, batch_hard_cosine_triplet

BCS_VALUES = (2.75, 3.0, 3.25, 3.5, 3.75, 4.0)


def query_head(input_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, input_dim),
        nn.ReLU(inplace=True),
        nn.Linear(input_dim, output_dim),
    )


class QueryTasks:

    def configure_tasks(self, dim, embedding_dim, identities, temperature,
                        momentum, triplet_fraction, margin, bcs_weight,
                        reid_weight):
        self.bcs_head = query_head(dim, len(BCS_VALUES))
        self.reid_head = query_head(dim, embedding_dim)
        self.r8_module = CrossLayerQueryEnhancement(dim=dim,
                                                    heads=4,
                                                    spatial=10)
        self.pcl_bank = TrainOnlyIdentityPrototypes(identities, embedding_dim,
                                                    temperature, momentum)
        self.triplet_fraction = triplet_fraction
        self.triplet_margin = margin
        self.bcs_weight = bcs_weight
        self.reid_weight = reid_weight

    def query_predictions(self, final, penultimate, p4):
        identity_queries = self.r8_module(final, penultimate, p4)
        embeddings = F.normalize(self.reid_head(identity_queries),
                                 dim=-1,
                                 eps=1e-12)
        return self.bcs_head(final), embeddings

    def matched_losses(self, logits, embeddings, bcs_labels, identities):
        if len(bcs_labels):
            bcs = F.cross_entropy(logits, bcs_labels)
        else:
            bcs = logits.sum() * 0.0
        triplet, anchors, _ = batch_hard_cosine_triplet(
            embeddings, identities, self.triplet_margin)
        pcl = self.pcl_bank(embeddings,
                            identities) if anchors else embeddings.sum() * 0.0
        reid = self.triplet_fraction * triplet + (1 -
                                                  self.triplet_fraction) * pcl
        return dict(loss_bcs=self.bcs_weight * bcs,
                    loss_reid=self.reid_weight * reid)
