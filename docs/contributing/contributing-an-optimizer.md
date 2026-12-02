# Contributing an Optimizer

To add a new optimizer to CARPS, you need to create a new Python file that defines a new optimizer 
class. This class should inherit from the `Optimizer` class defined in 
`carps/optimizers/optimizer.py`. You can have a look at the 
[optimizer template](https://github.com/automl/CARP-S-template/blob/main/my-optimizer.py) 
for inspiration.

Here's a step-by-step guide for how to add a new optimizer:

1. **Create a new Python file**: 
Create a new Python file in the `carps/optimizers/` directory.
For example, you might name it `my_optimizer.py`.


2. **Define your optimizer class**:
Define a new class that inherits from `Optimizer`. This class should implement the 
`convert_configspace` method, which takes a ConfigSpace configuration space and converts it to 
the optimizer's search space, and the `convert_to_trial` method, which converts a proposal from 
the optimizer to a TrialInfo object. Furthermore, a `_setup_optimizer` method should be implemented to
set up and return the optimizer to be used, as well as a `get_current_incumbent` method to extract 
the incumbent config and its cost. Finally, an `ask` method is required, which 
queries a new trial to evaluate from the optimizer and returns it as a TrialInfo object as well as a 
`tell` method, which takes a TrialInfo and TrialValue and updates the optimizer with the results of 
the trial. If your optimizer requires additional methods, you can implement them in your class. 


3. **Requirements file**: Create a requirements file and add the requirements for your optimizer.
   The file structure must be 
   `carps/container/recipes/optimizers/<optimizer_container_id>/<optimizer_container_id>_requirements.txt`,
   so for example, `carps/container/recipes/optimizers/my_optimizer/my_optimizer_requirements.txt`.

4. **Config files**: Add config files for the different optimizers under 
   `carps/configs/optimizer/my_optimizer/my_optimizer_config_{variant}.yaml`. 
   You can use the existing config files as a template.

Here's a basic example of what your `my_optimizer.py` file might look like:

```python
from ConfigSpace import Configuration, ConfigurationSpace
from carps.utils.trials import TrialInfo, TrialValue
from carps.optimizers.optimizer import Optimizer
from carps.loggers.abstract_logger import AbstractLogger
from carps.utils.types import Incumbent

class MyOptimizer(Optimizer):
    def __init__(
        self,
        task: Task,
        loggers: list[AbstractLogger] | None = None,
        expects_multiple_objectives: bool = False,  # noqa: FBT001, FBT002
        expects_fidelities: bool = False,  # noqa: FBT001, FBT002
    ) -> None:
        super().__init__(task, loggers, expects_multiple_objectives, expects_fidelities)
        # Initialize any additional attributes your optimizer needs here

    def convert_configspace(self, configspace: ConfigurationSpace) -> OptimizerSearchSpace:
        # Convert ConfigSpace configuration space to search space from optimizer.
        pass

    def convert_to_trial(self, optimizer_trial: OptimizerTrial) -> TrialInfo:
        # Convert proposal by optimizer to TrialInfo.
        pass

    def _setup_optimizer(self) -> Any:
        # Setup the optimizer.
        pass

    def get_current_incumbent(self) -> Incumbent:
        # Extract the incumbent config and cost.
        pass

    def ask(self) -> TrialInfo:
        # Ask the optimizer for a new trial to evaluate.
        pass

    def tell(self, trial_info: TrialInfo, trial_value: TrialValue) -> None:
        # Tell the optimizer a new trial.
        pass

    # Implement any additional methods your optimizer needs here
```

## Testing Optimizer Integration

Use the dummy tasks and test configuration spaces to verify quickly that a new optimizer handles all hyperparameter types (`Float`, `Integer`, `Categorical`, `OrdinalHyperparameter`, `Constant`) and conditional search spaces:

- Task configs in `carps/configs/task/DUMMY/`:
  - `all_hps.yaml`: Single-objective task with float, integer, categorical, ordinal, and constant hyperparameters.
  - `conditional.yaml`: Single-objective task with conditional hyperparameters (`EqualsCondition`).
- Python helper in `carps/objective_functions/dummy_problem.py`:
  - `get_test_configspaces(seed=...)` returns a list containing both configuration spaces (`get_all_hp_types_configspace()` and `get_conditional_configspace()`), which can be passed to `DummyObjectiveFunction(configuration_space=...)`.

When converting a proposed trial back into a `ConfigSpace.Configuration` inside `convert_to_trial`, optimizers that do not natively support conditional search spaces will propose values for inactive hyperparameters. Pass `allow_inactive_with_values=True` so `Configuration` accepts those proposals cleanly (the base `ObjectiveFunction.evaluate` then deactivates inactive hyperparameters before evaluation):

```python
config = Configuration(
    configuration_space=self.configspace,
    values=values,
    allow_inactive_with_values=True,
)
```
