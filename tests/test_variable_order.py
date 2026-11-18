"""Tests that objective functions hand a problem its variables in the problem's own order."""

from __future__ import annotations

import numpy as np
import pytest
from ConfigSpace import Configuration

from carps.objective_functions.bbob import BBOBObjectiveFunction
from carps.objective_functions.pymoo import PymooObjectiveFunction
from carps.utils.trials import TrialInfo


@pytest.mark.parametrize("problem_name", ["g1", "g2", "g19"])
def test_pymoo_evaluates_the_configured_point(problem_name: str) -> None:
    """What: a pymoo problem with more than ten variables is evaluated at the point the configuration names.

    How: builds a configuration at the problem's known optimum by variable name and checks the objective and the
    constraint values match pymoo's own evaluation of that point. ConfigSpace orders the names as strings, so a
    vector read in that order would put `x10` in position 2.
    """
    objective_function = PymooObjectiveFunction(problem_name=problem_name, seed=0)
    problem = objective_function._problem
    point = np.clip(np.atleast_2d(problem.pareto_set())[0], problem.xl, problem.xu)

    config = Configuration(
        objective_function.configspace, values={f"x{i}": float(v) for i, v in enumerate(point)}
    )
    value = objective_function.evaluate(TrialInfo(config=config))
    expected = problem.evaluate(point, return_as_dictionary=True)

    assert value.cost == pytest.approx(float(np.ravel(expected["F"])[0]), rel=1e-9, abs=1e-9)
    for index, constraint in enumerate(np.ravel(expected["G"])):
        assert value.additional_info[f"g{index}"] == pytest.approx(float(constraint), rel=1e-9, abs=1e-9)


def test_bbob_evaluates_the_configured_point() -> None:
    """What: a BBOB function in more than ten dimensions is evaluated at the point the configuration names.

    How: places the configuration at ioh's optimum by variable name and checks the cost is the optimal value.
    """
    objective_function = BBOBObjectiveFunction(fid=2, instance=1, dimension=16, seed=0)
    optimum = objective_function._problem.optimum

    config = Configuration(
        objective_function.configspace, values={f"x{i}": float(v) for i, v in enumerate(optimum.x)}
    )
    value = objective_function.evaluate(TrialInfo(config=config))

    assert value.cost == pytest.approx(optimum.y)
