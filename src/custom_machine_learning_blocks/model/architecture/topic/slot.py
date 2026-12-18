import torch
from torch import nn

from dataclasses import dataclass
from ...utils.gradient_reversal import grad_reverse

@dataclass
class TopicParticleModelConfig:
    n_samples: int = 16
    adversarial_strength: float = 1.0


class TopicParticleModel(nn.Module):

    def __init__(
        self,
        slot_attention: nn.Module,
        topic_flows: nn.Module,
        loo_flows: nn.Module,
        config: TopicParticleModelConfig = None,
    ):
        super().__init__()

        if config is None:
            config = TopicParticleModelConfig()

        self._conf = config

        self.slot_attention = slot_attention
        self.topic_flows = topic_flows
        self.loo_flows = loo_flows

    def forward(
        self,
        tokens: torch.Tensor,
        n_samples: int = None,
    ):

        if n_samples is None:
            n_samples = self._conf.n_samples

        # --------------------------------------------------
        # 1. Encode input tokens into topic states.
        # --------------------------------------------------

        # [B, N_TOKENS, D] -> [B, K, D]
        topic_states = self.slot_attention(tokens)

        # --------------------------------------------------
        # 2. Sample particles from independent topic flows.
        # --------------------------------------------------

        # particles:   [B, S, K, D]
        # particle_log_probs: [B, S, K]
        particles, particle_log_probs = (
            self.topic_flows.rsample_and_log_prob(
                topic_states,
                n_samples=n_samples,
            )
        )

        # --------------------------------------------------
        # 3. Evaluate particles using leave-one-out flows.
        # --------------------------------------------------

        # Reverse gradients into the topic encoder.
        adversarial_states = grad_reverse(
            topic_states,
            self._conf.adversarial_strength,
        )

        adversarial_particles = grad_reverse(
            particles,
            self._conf.adversarial_strength,
        )

        # [B, S, K]
        loo_log_probs = self.loo_flows.log_prob(
            adversarial_states,
            adversarial_particles,
        )

        # --------------------------------------------------
        # 4. Estimate per-topic KL divergence.
        # --------------------------------------------------

        # [B, S, K]
        kl_estimates = particle_log_probs - loo_log_probs

        # [B, K]
        topic_kl = kl_estimates.mean(dim=1)

        # Scalar
        kl_loss = topic_kl.mean()

        return {
            "topic_states": topic_states,
            "particles": particles,
            "particle_log_probs": particle_log_probs,
            "loo_log_probs": loo_log_probs,
            "kl_estimates": kl_estimates,
            "topic_kl": topic_kl,
            "kl_loss": kl_loss,
        }

    def adversarial_loss(self, output):

        # The GRL reverses encoder gradients through loo_log_probs,
        # but leaves LOO-flow parameter gradients unchanged.
        #
        # The -particle_log_probs term supplies the other part
        # of the negative KL gradient to the topic encoder.

        return (
            -output["particle_log_probs"].mean()
            -output["loo_log_probs"].mean()
        )

class TopicParticleModel(nn.Module):

    def __init__(
        self,
        slot_attention: nn.Module,
        topic_flows: nn.Module,
        loo_flows: nn.Module,
        config: TopicParticleModelConfig = None,
    ):
        super().__init__()

        if config is None:
            config = TopicParticleModelConfig()

        self._conf = config

        self.slot_attention = slot_attention
        self.topic_flows = topic_flows
        self.loo_flows = loo_flows

    def forward(
        self,
        tokens: torch.Tensor,
        n_samples: int = None,
    ):

        if n_samples is None:
            n_samples = self._conf.n_samples

        # --------------------------------------------------
        # 1. Encode input tokens into topic states.
        # --------------------------------------------------

        # [B, N_TOKENS, D] -> [B, K, D]
        topic_states = self.slot_attention(tokens)

        # --------------------------------------------------
        # 2. Sample particles from independent topic flows.
        # --------------------------------------------------

        # particles:   [B, S, K, D]
        # particle_log_probs: [B, S, K]
        particles, particle_log_probs = (
            self.topic_flows.rsample_and_log_prob(
                topic_states,
                n_samples=n_samples,
            )
        )

        # --------------------------------------------------
        # 3. Evaluate particles using leave-one-out flows.
        # --------------------------------------------------

        # Reverse gradients into the topic encoder.
        adversarial_states = grad_reverse(
            topic_states,
            self._conf.adversarial_strength,
        )

        adversarial_particles = grad_reverse(
            particles,
            self._conf.adversarial_strength,
        )

        # [B, S, K]
        loo_log_probs = self.loo_flows.log_prob(
            adversarial_states,
            adversarial_particles,
        )

        # --------------------------------------------------
        # 4. Estimate per-topic KL divergence.
        # --------------------------------------------------

        # [B, S, K]
        kl_estimates = particle_log_probs - loo_log_probs

        # [B, K]
        topic_kl = kl_estimates.mean(dim=1)

        # Scalar
        kl_loss = topic_kl.mean()

        return {
            "topic_states": topic_states,
            "particles": particles,
            "particle_log_probs": particle_log_probs,
            "loo_log_probs": loo_log_probs,
            "kl_estimates": kl_estimates,
            "topic_kl": topic_kl,
            "kl_loss": kl_loss,
        }

    def adversarial_loss(self, output):

        # The GRL reverses encoder gradients through loo_log_probs,
        # but leaves LOO-flow parameter gradients unchanged.
        #
        # The -particle_log_probs term supplies the other part
        # of the negative KL gradient to the topic encoder.

        return (
            -output["particle_log_probs"].mean()
            -output["loo_log_probs"].mean()
        )

class TopicParticleModel(nn.Module):

    def __init__(
        self,
        slot_attention: nn.Module,
        topic_flows: nn.Module,
        loo_flows: nn.Module,
        config: TopicParticleModelConfig = None,
    ):
        super().__init__()

        if config is None:
            config = TopicParticleModelConfig()

        self._conf = config

        self.slot_attention = slot_attention
        self.topic_flows = topic_flows
        self.loo_flows = loo_flows

    def forward(
        self,
        tokens: torch.Tensor,
        n_samples: int = None,
    ):

        if n_samples is None:
            n_samples = self._conf.n_samples

        # --------------------------------------------------
        # 1. Encode input tokens into topic states.
        # --------------------------------------------------

        # [B, N_TOKENS, D] -> [B, K, D]
        topic_states = self.slot_attention(tokens)

        # --------------------------------------------------
        # 2. Sample particles from independent topic flows.
        # --------------------------------------------------

        # particles:   [B, S, K, D]
        # particle_log_probs: [B, S, K]
        particles, particle_log_probs = (
            self.topic_flows.rsample_and_log_prob(
                topic_states,
                n_samples=n_samples,
            )
        )

        # --------------------------------------------------
        # 3. Evaluate particles using leave-one-out flows.
        # --------------------------------------------------

        # Reverse gradients into the topic encoder.
        adversarial_states = grad_reverse(
            topic_states,
            self._conf.adversarial_strength,
        )

        adversarial_particles = grad_reverse(
            particles,
            self._conf.adversarial_strength,
        )

        # [B, S, K]
        loo_log_probs = self.loo_flows.log_prob(
            adversarial_states,
            adversarial_particles,
        )

        # --------------------------------------------------
        # 4. Estimate per-topic KL divergence.
        # --------------------------------------------------

        # [B, S, K]
        kl_estimates = particle_log_probs - loo_log_probs

        # [B, K]
        topic_kl = kl_estimates.mean(dim=1)

        # Scalar
        kl_loss = topic_kl.mean()

        return {
            "topic_states": topic_states,
            "particles": particles,
            "particle_log_probs": particle_log_probs,
            "loo_log_probs": loo_log_probs,
            "kl_estimates": kl_estimates,
            "topic_kl": topic_kl,
            "kl_loss": kl_loss,
        }

    def adversarial_loss(self, output):

        # The GRL reverses encoder gradients through loo_log_probs,
        # but leaves LOO-flow parameter gradients unchanged.
        #
        # The -particle_log_probs term supplies the other part
        # of the negative KL gradient to the topic encoder.

        return (
            -output["particle_log_probs"].mean()
            -output["loo_log_probs"].mean()
        )


class TopicParticleModel(nn.Module):

    def __init__(
        self,
        slot_attention: nn.Module,
        topic_flows: nn.Module,
        loo_flows: nn.Module,
        config: TopicParticleModelConfig = None,
    ):
        super().__init__()

        if config is None:
            config = TopicParticleModelConfig()

        self._conf = config

        self.slot_attention = slot_attention
        self.topic_flows = topic_flows
        self.loo_flows = loo_flows

    def forward(
        self,
        tokens: torch.Tensor,
        magnitude: torch.Tensor,
        n_samples: int = None,
    ):

        if n_samples is None:
            n_samples = self._conf.n_samples

        # --------------------------------------------------
        # 1. Encode input tokens into topic states.
        # --------------------------------------------------

        # [B, N_TOKENS, D] -> [B, K, D]
        topic_states = self.slot_attention(tokens)

        # --------------------------------------------------
        # 2. Sample particles from independent topic flows.
        # --------------------------------------------------

        # particles:   [B, S, K, D]
        # particle_log_probs: [B, S, K]
        particles, particle_log_probs = (
            self.topic_flows.rsample_and_log_prob(
                topic_states,
                n_samples=n_samples,
            )
        )

        # --------------------------------------------------
        # 3. Evaluate particles using leave-one-out flows.
        # --------------------------------------------------

        # Reverse gradients into the topic encoder.
        adversarial_states = grad_reverse(
            topic_states,
            self._conf.adversarial_strength,
        )

        adversarial_particles = grad_reverse(
            particles,
            self._conf.adversarial_strength,
        )

        # [B, S, K]
        loo_log_probs = self.loo_flows.log_prob(
            adversarial_states,
            adversarial_particles,
        )

        # --------------------------------------------------
        # 4. Estimate per-topic KL divergence.
        # --------------------------------------------------

        # [B, S, K]
        kl_estimates = particle_log_probs - loo_log_probs

        # [B, K]
        topic_kl = kl_estimates.mean(dim=1)

        # Scalar
        kl_loss = topic_kl.mean()

        return {
            "topic_states": topic_states,
            "particles": particles,
            "particle_log_probs": particle_log_probs,
            "loo_log_probs": loo_log_probs,
            "kl_estimates": kl_estimates,
            "topic_kl": topic_kl,
            "kl_loss": kl_loss,
        }

    def adversarial_loss(self, output):

        # The GRL reverses encoder gradients through loo_log_probs,
        # but leaves LOO-flow parameter gradients unchanged.
        #
        # The -particle_log_probs term supplies the other part
        # of the negative KL gradient to the topic encoder.

        return (
            -output["particle_log_probs"].mean()
            -output["loo_log_probs"].mean()
        )

class RoPETopicParticleModel(nn.Module):

    def __init__(
        self,
        slot_attention: nn.Module,
        topic_flows: nn.Module,
        loo_flows: nn.Module,
        config: TopicParticleModelConfig = None,
    ):
        super().__init__()

        if config is None:
            config = TopicParticleModelConfig()

        self._conf = config

        self.slot_attention = slot_attention
        self.topic_flows = topic_flows
        self.loo_flows = loo_flows

    def forward(
        self,
        tokens: torch.Tensor,
        magnitude: torch.Tensor,
        n_samples: int = None,
    ):

        if n_samples is None:
            n_samples = self._conf.n_samples

        # --------------------------------------------------
        # 1. Encode input tokens into topic states.
        # --------------------------------------------------

        # [B, N_TOKENS, D] -> [B, K, D]
        topic_states = self.slot_attention(tokens, magnitude=magnitude)

        # --------------------------------------------------
        # 2. Sample particles from independent topic flows.
        # --------------------------------------------------

        # particles:   [B, S, K, D]
        # particle_log_probs: [B, S, K]
        particles, particle_log_probs = (
            self.topic_flows.rsample_and_log_prob(
                topic_states,
                n_samples=n_samples,
            )
        )

        # --------------------------------------------------
        # 3. Evaluate particles using leave-one-out flows.
        # --------------------------------------------------

        # Reverse gradients into the topic encoder.
        adversarial_states = grad_reverse(
            topic_states,
            self._conf.adversarial_strength,
        )

        adversarial_particles = grad_reverse(
            particles,
            self._conf.adversarial_strength,
        )

        # [B, S, K]
        loo_log_probs = self.loo_flows.log_prob(
            adversarial_states,
            adversarial_particles,
        )

        # --------------------------------------------------
        # 4. Estimate per-topic KL divergence.
        # --------------------------------------------------

        # [B, S, K]
        kl_estimates = particle_log_probs - loo_log_probs

        # [B, K]
        topic_kl = kl_estimates.mean(dim=1)

        # Scalar
        kl_loss = topic_kl.mean()

        return {
            "topic_states": topic_states,
            "particles": particles,
            "particle_log_probs": particle_log_probs,
            "loo_log_probs": loo_log_probs,
            "kl_estimates": kl_estimates,
            "topic_kl": topic_kl,
            "kl_loss": kl_loss,
        }

    def adversarial_loss(self, output):

        # The GRL reverses encoder gradients through loo_log_probs,
        # but leaves LOO-flow parameter gradients unchanged.
        #
        # The -particle_log_probs term supplies the other part
        # of the negative KL gradient to the topic encoder.

        return (
            -output["particle_log_probs"].mean()
            -output["loo_log_probs"].mean()
        )

class TopicParticleModel(nn.Module):

    def __init__(
        self,
        slot_attention: nn.Module,
        topic_flows: nn.Module,
        loo_flows: nn.Module,
        config: TopicParticleModelConfig = None,
    ):
        super().__init__()

        if config is None:
            config = TopicParticleModelConfig()

        self._conf = config

        self.slot_attention = slot_attention
        self.topic_flows = topic_flows
        self.loo_flows = loo_flows

    def forward(
        self,
        tokens: torch.Tensor,
        n_samples: int = None,
    ):

        if n_samples is None:
            n_samples = self._conf.n_samples

        # --------------------------------------------------
        # 1. Encode input tokens into topic states.
        # --------------------------------------------------

        # [B, N_TOKENS, D] -> [B, K, D]
        topic_states = self.slot_attention(tokens)

        # --------------------------------------------------
        # 2. Sample particles from independent topic flows.
        # --------------------------------------------------

        # particles:   [B, S, K, D]
        # particle_log_probs: [B, S, K]
        particles, particle_log_probs = (
            self.topic_flows.rsample_and_log_prob(
                topic_states,
                n_samples=n_samples,
            )
        )

        # --------------------------------------------------
        # 3. Evaluate particles using leave-one-out flows.
        # --------------------------------------------------

        # Reverse gradients into the topic encoder.
        adversarial_states = grad_reverse(
            topic_states,
            self._conf.adversarial_strength,
        )

        adversarial_particles = grad_reverse(
            particles,
            self._conf.adversarial_strength,
        )

        # [B, S, K]
        loo_log_probs = self.loo_flows.log_prob(
            adversarial_states,
            adversarial_particles,
        )

        # --------------------------------------------------
        # 4. Estimate per-topic KL divergence.
        # --------------------------------------------------

        # [B, S, K]
        kl_estimates = particle_log_probs - loo_log_probs

        # [B, K]
        topic_kl = kl_estimates.mean(dim=1)

        # Scalar
        kl_loss = topic_kl.mean()

        return {
            "topic_states": topic_states,
            "particles": particles,
            "particle_log_probs": particle_log_probs,
            "loo_log_probs": loo_log_probs,
            "kl_estimates": kl_estimates,
            "topic_kl": topic_kl,
            "kl_loss": kl_loss,
        }

    def adversarial_loss(self, output):

        # The GRL reverses encoder gradients through loo_log_probs,
        # but leaves LOO-flow parameter gradients unchanged.
        #
        # The -particle_log_probs term supplies the other part
        # of the negative KL gradient to the topic encoder.

        return (
            -output["particle_log_probs"].mean()
            -output["loo_log_probs"].mean()
        )