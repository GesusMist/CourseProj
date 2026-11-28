"""Pure Euler sigma-space conversion; live scheduler state is never passed in.

The caller must verify the installed, loaded EulerDiscreteScheduler against a
separate disposable instance. No support for churn or other solver families is
implied by this analytic helper.
"""
import math


def euler_clean_coefficients(sigma, prediction_type="v_prediction", s_churn=0.0):
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative")
    if s_churn != 0:
        raise ValueError("only zero stochastic churn is supported")
    if prediction_type == "v_prediction":
        return 1.0 / (1.0 + sigma * sigma), -sigma / math.sqrt(1.0 + sigma * sigma)
    if prediction_type == "epsilon":
        return 1.0, -sigma
    raise ValueError("unsupported prediction_type: " + str(prediction_type))


def predict_clean_latent(sample, model_output, sigma, prediction_type="v_prediction", s_churn=0.0):
    """Return FP32 clean estimate from the unscaled current Euler sample.

    This must receive the sample before scale_model_input, plus the output after
    native CFG. Both arguments retain their input derivative paths.
    """
    import torch
    if sample.shape != model_output.shape or sample.device != model_output.device:
        raise ValueError("sample/model_output shapes and devices must agree")
    if not sample.is_floating_point() or not model_output.is_floating_point():
        raise TypeError("sample and model output must be floating point")
    if not torch.isfinite(sample).all() or not torch.isfinite(model_output).all():
        raise ValueError("nonfinite sample or model output")
    a, b = euler_clean_coefficients(float(sigma), prediction_type, s_churn)
    return a * sample.float() + b * model_output.float()
