import torch
from torch import nn
import torch.nn.functional as F

# Count Loss Generally
class CountLoss():

    def __init__(self):
        pass

# NB
class NB(CountLoss):

    def __init__(self):
        pass

    def logit_loss():
        pass

def zinb_log_likelihood(
    counts: torch.Tensor,
    logits: torch.Tensor,
    log_means: torch.Tensor,
    log_dispersions: torch.Tensor,
    eps: float = 1e-8,
):
    """
    Zero-inflated negative binomial log likelihood.

    Parameters
    ----------
    counts:
        Observed counts, shape [..., F].

    logits:
        Zero-inflation logits, shape [..., F].

    log_means:
        Log mean expression, shape [..., F].

    log_dispersions:
        Log inverse dispersion, shape [..., F].

    Returns
    -------
    log_likelihood:
        Element-wise log likelihood, shape [..., F].
    """

    # Positive NB parameters
    mu = log_means.exp()
    theta = log_dispersions.exp()

    # Log probabilities
    log_theta_mu = torch.log(theta + mu)

    log_nb = (
        torch.lgamma(counts + theta)
        - torch.lgamma(theta)
        - torch.lgamma(counts + 1)
        + theta * (log_dispersions - log_theta_mu)
        + counts * (log_means - log_theta_mu)
    )

    # Zero-inflation probabilities
    log_pi = F.logsigmoid(logits)
    log_one_minus_pi = F.logsigmoid(-logits)

    # For zero counts:
    # log(pi + (1-pi) * NB(0))
    log_prob_zero = torch.logaddexp(
        log_pi,
        log_one_minus_pi + log_nb,
    )

    # For nonzero counts:
    # log(1-pi) + log NB(x)
    log_prob_nonzero = log_one_minus_pi + log_nb

    return torch.where(
        counts == 0,
        log_prob_zero,
        log_prob_nonzero,
    )


# ZINB

# Multinomial losses

# Dirichlet Multinomial losses