"""Adds the Lassobench benchmarks as objective functions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import LassoBench
import numpy as np
from ConfigSpace import ConfigurationSpace, UniformFloatHyperparameter

from carps.objective_functions.objective_function import ObjectiveFunction
from carps.utils.trials import TrialInfo, TrialValue

if TYPE_CHECKING:
    from carps.loggers.abstract_logger import AbstractLogger


benchmark_names = [
    # Synthetic
    "synt_simple",  # 60 dim
    "synt_medium",  # 100 dim
    "synt_high",  # 300 dim
    "synt_hard",  # 1000 dim
    # Real-world
    "Breast_cancer",  # 10 dim
    "Diabetes",  # 8 dim
    "leukemia",  # 7129 dim
    "DNA",  # 180 dim
    "RCV1",  # 19959 dim
]

benchmarks = [
    "SyntheticBenchmark",
    "RealBenchmark",
]


class LassoBenchObjectiveFunction(ObjectiveFunction):
    """LassoBench ObjectiveFunction class."""

    def __init__(
        self,
        benchmark_name: str,
        noise: float | None = None,
        seed: int | None = None,
        loggers: list[AbstractLogger] | None = None,
    ):
        """LassoBench ObjectiveFunction."""
        super().__init__(loggers)

        self.benchmark = self._resolve_benchmark(benchmark_name, noise=noise, seed=seed)
        self._configspace = self._get_configuration_space(self.benchmark)

    @classmethod
    def _resolve_benchmark(
        cls, benchmark_name: str, noise: float | None = None, seed: int | None = None
    ) -> LassoBench.SyntheticBenchmark | LassoBench.RealBenchmark:
        """Resolve the benchmark based on the benchmark name.

        Args:
            benchmark_name (str): The name of the benchmark.
            noise (float | None): The noise level for the benchmark.
            seed (int | None): The seed for the benchmark.

        Returns:
            LassoBench.SyntheticBenchmark | LassoBench.RealBenchmark: The resolved benchmark object.
        """
        if benchmark_name in ["synt_simple", "synt_medium", "synt_high", "synt_hard"]:
            return LassoBench.SyntheticBenchmark(pick_bench=benchmark_name, noise=noise, seed=seed)
        if benchmark_name in ["Breast_cancer", "Diabetes", "leukemia", "DNA", "RCV1"]:
            return LassoBench.RealBenchmark(pick_data=benchmark_name, seed=seed)

        raise ValueError(f"Invalid benchmark name: {benchmark_name}")

    @classmethod
    def _get_configuration_space_by_name(cls, benchmark_name: str) -> ConfigurationSpace:
        """Get the configuration space for the benchmark based on the benchmark name.

        Hint: makes it way easier to construct hydra configs ;)

        Args:
            benchmark_name (str): The name of the benchmark.

        Returns:
            ConfigurationSpace: The configuration space.
        """
        return cls._get_configuration_space(cls._resolve_benchmark(benchmark_name))

    @classmethod
    def _get_dimensionality_by_name(cls, benchmark_name: str) -> int:
        return len(cls._get_configuration_space(cls._resolve_benchmark(benchmark_name)))

    @classmethod
    def _get_configuration_space(
        cls, benchmark: LassoBench.SyntheticBenchmark | LassoBench.RealBenchmark
    ) -> ConfigurationSpace:
        """Get the configuration space for the benchmark.

        Returns:
            ConfigurationSpace: The configuration space.
        """
        n_feat = benchmark.n_features
        bounds = [(-1, 1)] * n_feat
        cs = ConfigurationSpace()
        for i, bound in enumerate(bounds):
            cs.add(UniformFloatHyperparameter(f"x_{i}", lower=bound[0], upper=bound[1]))

        return cs

    @property
    def configspace(self) -> ConfigurationSpace:
        """Return the configuration space.

        Returns:
            ConfigurationSpace: The configuration space.
        """
        return self._configspace

    def _evaluate(self, trial_info: TrialInfo) -> TrialValue:
        """Evaluate objective function.

        Parameters
        ----------
        trial_info : TrialInfo
            Dataclass with configuration, seed, budget, instance, name, checkpoint.

        Returns:
        -------
        TrialValue
            Value of the trial, i.e.:
                - cost : float | list[float]
                - time : float, defaults to 0.0
                - status : StatusType, defaults to StatusType.SUCCESS
                - starttime : float, defaults to 0.0
                - endtime : float, defaults to 0.0
                - additional_info : dict[str, Any], defaults to {}
        """
        config = np.array(trial_info.config.get_array())

        # Evaluate the configuration at the given budget
        loss = self.benchmark.evaluate(config)

        return TrialValue(cost=loss)  # Assuming a constant cost for simplicity


if __name__ == "__main__":
    # Example usage
    objective_function = LassoBenchObjectiveFunction(benchmark_name="RCV1", noise=0.0, seed=42)
    trial_info = TrialInfo(
        config=objective_function.configspace.sample_configuration(),
        seed=42,
        budget=None,
        instance=None,
        name=None,
        checkpoint=None,
    )
    trial_value = objective_function._evaluate(trial_info)

    print(f"Trial Value: {trial_value.cost}")

    cs_formatted_json = objective_function.configspace.to_serialized_dict()
    print(cs_formatted_json)

    # To .yaml
    import yaml

    cs_formatted_yaml = yaml.dump(cs_formatted_json, sort_keys=False)
    print(cs_formatted_yaml)
