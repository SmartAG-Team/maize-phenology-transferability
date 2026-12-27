"""simulation common objectives implementation."""
from __future__ import annotations

import numpy as np
import torch
from simulation.common.observations import _weights


def range_nll(probabilities, lower_category, upper_category):
    """Negative log mass over an observed category range, one loss per visit."""
    lower = (lower_category.to(device=probabilities.device, dtype=torch.long) if torch.is_tensor(lower_category)
             else torch.tensor(np.array(lower_category, copy=True), device=probabilities.device, dtype=torch.long))
    upper = (upper_category.to(device=probabilities.device, dtype=torch.long) if torch.is_tensor(upper_category)
             else torch.tensor(np.array(upper_category, copy=True), device=probabilities.device, dtype=torch.long))
    if lower.shape != (len(probabilities),) or upper.shape != lower.shape:
        raise ValueError('One aligned category interval per probability row required')
    if ((lower < 0) | (upper >= probabilities.shape[1]) | (lower > upper)).any():
        raise ValueError('Valid ordered category indices required')
    category = torch.arange(probabilities.shape[1], device=probabilities.device)
    allowed = (category[None] >= lower[:, None]) & (category[None] <= upper[:, None])
    mass = torch.where(allowed, probabilities, torch.zeros_like(probabilities)).sum(1)
    return -mass.clamp_min(1e-10).log()


def _link_probability(link, prediction, visits):
    device = next(link.parameters()).device
    return link(torch.as_tensor(prediction, dtype=torch.float32, device=device),
        torch.tensor(visits.visit_das.to_numpy(copy=True), dtype=torch.float32, device=device),
        torch.tensor(visits._stat.to_numpy(copy=True), dtype=torch.long, device=device))


def _full_loss(predicted, dates, visits, link, joint_weight):
    device = predicted.device
    loss = predicted.sum() * 0
    if len(dates):
        p = predicted[torch.tensor(dates.u.to_numpy(), device=device), torch.tensor(dates['head'].to_numpy(), device=device)]
        target = torch.tensor(dates.observed.to_numpy(), dtype=torch.float32, device=device)
        weight = torch.tensor(_weights(dates), dtype=torch.float32, device=device)
        loss = loss + ((p - target).abs() * weight).sum() / 10
    if joint_weight > 0 and len(visits):
        p = _link_probability(link, predicted[torch.tensor(visits.u.to_numpy(), device=device)], visits)
        weight = torch.tensor(_weights(visits, True), dtype=torch.float32, device=device)
        error = range_nll(p, visits._lo.to_numpy(), visits._hi.to_numpy())
        loss = loss + float(joint_weight) * (error * weight).sum() + link.penalty()
    return loss
