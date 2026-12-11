from awesomepkf.utils.exceptions import ParamError

__all__ = ["linear", "nonLinear"]


def apply_model_overrides(instance, overrides: dict) -> None:
    """Set build-time overrides on a model; reject names it does not have (typos)."""
    unknown = sorted(k for k in overrides if not hasattr(instance, k))
    if unknown:
        raise ParamError(
            f"Unknown parameter(s) {unknown} for model {instance.MODEL_NAME!r}."
        )
    # shortcut: a scalar already baked into the symbolic g/f/h at construction
    # (e.g. `a` of model_x1_y1_multiplicative) is set but has no effect; make
    # it a constructor argument, or rebuild the expressions, when one is needed.
    for k, v in overrides.items():
        setattr(instance, k, v)
