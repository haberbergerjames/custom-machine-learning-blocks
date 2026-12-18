import torch
from torch import nn
from torch.func import stack_module_state, functional_call, vmap
import zuko

from dataclasses import dataclass


@dataclass
class NormalizingFlowConfig:
    features: int = 64
    context: int = 128
    transforms: int = 4
    hidden_features: tuple[int, ...] = (128, 128)


@dataclass
class NormalizingFlowSetConfig(NormalizingFlowConfig):
    nflows: int = 128


class NormalizingFlowSet(nn.Module):

    def __init__(
        self,
        normalizing_flow_config: NormalizingFlowSetConfig = None,
    ):
        super().__init__()

        if normalizing_flow_config is None:
            normalizing_flow_config = NormalizingFlowSetConfig()

        self._conf = normalizing_flow_config

        # Create independently initialized flows.
        flows = [
            zuko.flows.RealNVP(
                features=self._conf.features,
                context=self._conf.context,
                transforms=self._conf.transforms,
                hidden_features=self._conf.hidden_features,
            )
            for _ in range(self._conf.nflows)
        ]

        # Materialize any lazy parameters before stacking.
        dummy_context = torch.zeros(1, self._conf.context)

        for flow in flows:
            dist = flow(dummy_context)
            dist.rsample_and_log_prob((1,))

        # Stack parameters and buffers across flows.
        params, buffers = stack_module_state(flows)

        # Keep one flow as the functional-call template.
        self.flow_template = flows[0]

        # The template's parameters are not used for optimization.
        for parameter in self.flow_template.parameters():
            parameter.requires_grad_(False)

        # Register the stacked parameters with this module.
        self._param_names = {}

        for i, (name, value) in enumerate(params.items()):
            attr_name = f"stacked_param_{i}"
            self.register_parameter(
                attr_name,
                nn.Parameter(value),
            )
            self._param_names[name] = attr_name

        # Register stacked buffers.
        self._buffer_names = {}

        for i, (name, value) in enumerate(buffers.items()):
            attr_name = f"stacked_buffer_{i}"
            self.register_buffer(attr_name, value)
            self._buffer_names[name] = attr_name

    def _get_stacked_state(self):
        params = {
            name: getattr(self, attr_name)
            for name, attr_name in self._param_names.items()
        }

        buffers = {
            name: getattr(self, attr_name)
            for name, attr_name in self._buffer_names.items()
        }

        return params, buffers

    def rsample_and_log_prob(
        self,
        context: torch.Tensor,
        n_samples: int = 128,
    ):
        """
        Args:
            context: [B, K, C]
            n_samples: Number of samples per flow.

        Returns:
            samples:   [B, S, K, F]
            log_probs: [B, S, K]
        """

        if context.ndim != 3:
            raise ValueError(
                f"Expected context [B, K, C], got {context.shape}"
            )

        batch_size, nflows, context_dim = context.shape

        if nflows != self._conf.nflows:
            raise ValueError(
                f"Expected {self._conf.nflows} topics, got {nflows}"
            )

        if context_dim != self._conf.context:
            raise ValueError(
                f"Expected context dimension {self._conf.context}, "
                f"got {context_dim}"
            )

        params, buffers = self._get_stacked_state()

        all_samples = []
        all_log_probs = []

        for k in range(nflows):

            # Select the parameters belonging to topic k.
            params_k = {
                name: value[k]
                for name, value in params.items()
            }

            buffers_k = {
                name: value[k]
                for name, value in buffers.items()
            }

            # Context for this topic: [B, C]
            context_k = context[:, k, :]

            # Construct the conditional distribution.
            dist = functional_call(
                self.flow_template,
                (params_k, buffers_k),
                (context_k,),
            )

            # Samples:   [S, B, F]
            # Log probs: [S, B]
            samples_k, log_probs_k = dist.rsample_and_log_prob(
                (n_samples,)
            )

            all_samples.append(samples_k)
            all_log_probs.append(log_probs_k)

        # [S, B, K, F]
        samples = torch.stack(all_samples, dim=2)

        # [S, B, K]
        log_probs = torch.stack(all_log_probs, dim=2)

        # [B, S, K, F]
        samples = samples.permute(1, 0, 2, 3)

        # [B, S, K]
        log_probs = log_probs.permute(1, 0, 2)

        return samples, log_probs

@dataclass
class LeaveOneOutNormalizingFlowConfig(NormalizingFlowConfig):
    features: int = 64
    nflows: int = 128
    transforms: int = 4
    hidden_features: tuple[int, ...] = (128, 128)


class LeaveOneOutNormalizingFlowSet(nn.Module):

    def __init__(
        self,
        config: LeaveOneOutNormalizingFlowConfig = None,
    ):
        super().__init__()

        if config is None:
            config = LeaveOneOutNormalizingFlowConfig()

        self._conf = config

        # Each flow receives all topics except its own.
        self.context_features = (
            (self._conf.nflows - 1) * self._conf.features
        )

        self.flows = nn.ModuleList([
            zuko.flows.RealNVP(
                features=self._conf.features,
                context=self.context_features,
                transforms=self._conf.transforms,
                hidden_features=self._conf.hidden_features,
            )
            for _ in range(self._conf.nflows)
        ])

        # Materialize lazy parameters.
        dummy_context = torch.zeros(1, self.context_features)

        for flow in self.flows:
            dist = flow(dummy_context)
            dist.rsample_and_log_prob((1,))

    def log_prob(
        self,
        topic_states: torch.Tensor,
        particles: torch.Tensor,
    ) -> torch.Tensor:
        """
        Evaluate particles under leave-one-out conditional flows.

        Args:
            topic_states: [B, K, D]
            particles:    [B, S, K, D]

        Returns:
            log_probs:    [B, S, K]
        """

        if topic_states.ndim != 3:
            raise ValueError(
                f"Expected topic_states [B, K, D], "
                f"got {topic_states.shape}"
            )

        if particles.ndim != 4:
            raise ValueError(
                f"Expected particles [B, S, K, D], "
                f"got {particles.shape}"
            )

        batch_size, nflows, features = topic_states.shape

        if nflows != self._conf.nflows:
            raise ValueError(
                f"Expected {self._conf.nflows} topics, got {nflows}"
            )

        if features != self._conf.features:
            raise ValueError(
                f"Expected feature dimension {self._conf.features}, "
                f"got {features}"
            )

        if particles.shape[0] != batch_size:
            raise ValueError("Batch dimensions do not match.")

        if particles.shape[2:] != (nflows, features):
            raise ValueError(
                f"Expected particles with trailing shape "
                f"({nflows}, {features}), got {particles.shape[2:]}"
            )

        log_probs = []

        for k, flow in enumerate(self.flows):

            # All topics except k: [B, K-1, D]
            context_k = torch.cat(
                [
                    topic_states[:, :k, :],
                    topic_states[:, k + 1:, :],
                ],
                dim=1,
            )

            # Flatten the remaining topics: [B, (K-1)*D]
            context_k = context_k.flatten(start_dim=1)

            # Particles for topic k: [B, S, D]
            particles_k = particles[:, :, k, :]

            # Zuko expects [S, B, D].
            particles_k = particles_k.transpose(0, 1)

            # Conditional distribution q(z_k | Z_-k).
            dist = flow(context_k)

            # [S, B]
            log_prob_k = dist.log_prob(particles_k)

            # [B, S]
            log_probs.append(log_prob_k.transpose(0, 1))

        # [B, S, K]
        return torch.stack(log_probs, dim=-1)

    def forward(
        self,
        topic_states: torch.Tensor,
        particles: torch.Tensor,
    ) -> torch.Tensor:

        return self.log_prob(topic_states, particles)