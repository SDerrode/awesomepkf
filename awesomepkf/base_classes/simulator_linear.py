from awesomepkf.base_classes.simulator_base import BaseDataSimulator
from awesomepkf.classes.linear_pkf import Linear_PKF
from awesomepkf.classes.param_linear import ParamLinear
from awesomepkf.models.linear import ModelFactoryLinear

__all__ = ["LinearDataSimulator"]


class LinearDataSimulator(BaseDataSimulator):

    def default_filename(self) -> str:
        return f"dataLinear_{self.model_name}.csv"

    def create_model(self):
        return ModelFactoryLinear.create(self.model_name)

    def create_param(self, dim_x, dim_y, params):
        return ParamLinear(self.verbose, dim_x, dim_y, **params)

    def create_pkf(self):
        return Linear_PKF(self.param, sKey=self.sKey, verbose=self.verbose)
