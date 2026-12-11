from awesomepkf.utils.exceptions import ParamError

__all__ = ["linear", "nonLinear"]


def apply_model_overrides(instance, overrides: dict) -> None:
    """Set build-time overrides on a model; reject names it does not have (typos)."""
    unknown = sorted(k for k in overrides if not hasattr(instance, k))
    if unknown:
        raise ParamError(
            f"Unknown parameter(s) {unknown} for model {instance.MODEL_NAME!r}."
        )
    for k, v in overrides.items():
        setattr(instance, k, v)
    # A scalar read by symbolic_model (e.g. `a` of model_x1_y1_multiplicative) is
    # baked into the compiled g/f/h at construction: recompile with the new value.
    if overrides and hasattr(instance, "_build_symbolic_model"):
        instance._build_symbolic_model()
