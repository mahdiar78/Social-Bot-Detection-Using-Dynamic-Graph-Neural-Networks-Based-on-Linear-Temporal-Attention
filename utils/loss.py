import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)  
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            focal_loss = alpha_t * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def one_snapshot_loss(criterion, output, label, exist_nodes):
    output = output[torch.where(exist_nodes == 1)]
    label = label[torch.where(exist_nodes == 1)]
    loss = criterion(output, label)
    return loss


def all_snapshots_loss(criterion, output, label, exist_nodes, coefficient=1.1):
    snapshot_num = output.shape[0]
    loss_coefficient = [coefficient ** i for i in range(snapshot_num)]
    total_loss = 0
    for i in range(snapshot_num):
        if torch.all(exist_nodes[i] == 0):
            continue
        loss = one_snapshot_loss(criterion, output[i], label[i], exist_nodes[i])
        total_loss += loss * loss_coefficient[i]
    return total_loss
