# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Cosmos3 joint UniPC scheduler fast path.

The joint edit pipeline uses the flow-matching UniPC configuration with solver
order 2. Its sigma schedule and solver coefficients depend only on the
timestep index, so the scalar log/expm1/solve work can run once on CPU when the
timesteps are built. The tensor update then uses Python coefficients and stays
inside the regular diffusers scheduler lifecycle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from diffusers import UniPCMultistepScheduler


@dataclass(frozen=True)
class _Coefficients:
    sigma_t: float
    a: float
    b: float
    c: float
    rk: float | None = None
    rho0: float = 0.0
    rho1: float = 0.0


class Cosmos3UniPCScheduler(UniPCMultistepScheduler):
    """UniPC with a precomputed coefficient table for the joint edit config.

    The fast path covers the joint profile's flow-prediction, ``predict_x0``,
    ``bh2``, solver-order-2 configuration. Other scheduler configurations and
    orders fall back to diffusers' implementation.
    """

    _predictor: dict[tuple[int, int], _Coefficients] | None = None
    _corrector: dict[tuple[int, int], _Coefficients] | None = None
    _x0_sigma: tuple[float, ...] | None = None

    def set_timesteps(self, *args, **kwargs):
        super().set_timesteps(*args, **kwargs)
        self._build_coefficients()
        return None

    def _fast_supported(self) -> bool:
        config = self.config
        return (
            config.solver_order == 2
            and config.solver_type == "bh2"
            and bool(config.predict_x0)
            and config.prediction_type == "flow_prediction"
            and not bool(config.thresholding)
            and getattr(config, "solver_p", None) is None
            and self._predictor is not None
            and self._corrector is not None
            and self._x0_sigma is not None
        )

    def _build_coefficients(self) -> None:
        self._predictor = None
        self._corrector = None
        self._x0_sigma = None
        if (
            self.config.solver_order != 2
            or self.config.solver_type != "bh2"
            or not bool(self.config.predict_x0)
            or self.config.prediction_type != "flow_prediction"
            or bool(self.config.thresholding)
            or getattr(self.config, "solver_p", None) is not None
        ):
            return

        sigmas = self.sigmas.detach().to(device="cpu", dtype=torch.float64)
        if sigmas.numel() != len(self.timesteps) + 1:
            return

        def alpha(sigma: float) -> float:
            return 1.0 - sigma

        def lambd(sigma: float) -> float:
            if sigma == 0.0:
                return math.inf
            return math.log(alpha(sigma) / sigma)

        def phi(h: float) -> tuple[float, float]:
            hh = -h
            h_phi_1 = math.expm1(hh)
            return h_phi_1, math.expm1(hh)

        predictor: dict[tuple[int, int], _Coefficients] = {}
        corrector: dict[tuple[int, int], _Coefficients] = {}
        x0_sigma: list[float] = []
        for step in range(len(self.timesteps)):
            sigma = float(sigmas[step])
            x0_sigma.append(sigma)

            # Predictor: integrate from sigma[step] to sigma[step + 1].
            sigma_t = float(sigmas[step + 1])
            sigma_s0 = float(sigmas[step])
            alpha_t = alpha(sigma_t)
            h = lambd(sigma_t) - lambd(sigma_s0)
            h_phi_1, b_h = phi(h)
            a = sigma_t / sigma_s0
            b = alpha_t * h_phi_1
            c = alpha_t * b_h
            predictor[(step, 1)] = _Coefficients(sigma_t=sigma_t, a=a, b=b, c=c)
            if step >= 1:
                rk = (lambd(float(sigmas[step - 1])) - lambd(sigma_s0)) / h
                predictor[(step, 2)] = _Coefficients(
                    sigma_t=sigma_t,
                    a=a,
                    b=b,
                    c=c,
                    rk=rk,
                    rho0=0.5,
                )

            # Corrector: correct the current sample from sigma[step - 1] to sigma[step].
            if step == 0:
                continue
            sigma_t = float(sigmas[step])
            sigma_s0 = float(sigmas[step - 1])
            alpha_t = alpha(sigma_t)
            h = lambd(sigma_t) - lambd(sigma_s0)
            h_phi_1, b_h = phi(h)
            a = sigma_t / sigma_s0
            b = alpha_t * h_phi_1
            c = alpha_t * b_h
            corrector[(step, 1)] = _Coefficients(
                sigma_t=sigma_t,
                a=a,
                b=b,
                c=c,
                rho1=0.5,
            )
            if step >= 2:
                rk = (lambd(float(sigmas[step - 2])) - lambd(sigma_s0)) / h
                rho0, rho1 = self._corrector_rhos(rk, h)
                corrector[(step, 2)] = _Coefficients(
                    sigma_t=sigma_t,
                    a=a,
                    b=b,
                    c=c,
                    rk=rk,
                    rho0=rho0,
                    rho1=rho1,
                )

        self._predictor = predictor
        self._corrector = corrector
        self._x0_sigma = tuple(x0_sigma)

    @staticmethod
    def _corrector_rhos(rk: float, h: float) -> tuple[float, float]:
        hh = -h
        h_phi_1 = math.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1.0
        b_h = math.expm1(hh)
        b0 = h_phi_k / b_h
        factorial = 2.0
        h_phi_k = h_phi_k / hh - 1.0 / factorial
        b1 = h_phi_k * factorial / b_h
        matrix = torch.tensor([[1.0, 1.0], [rk, 1.0]], dtype=torch.float64)
        rhs = torch.tensor([b0, b1], dtype=torch.float64)
        rho = torch.linalg.solve(matrix, rhs)
        return float(rho[0]), float(rho[1])

    def convert_model_output(self, model_output: torch.Tensor, *args, sample=None, **kwargs):
        if self._fast_supported() and sample is not None:
            sigma = self._x0_sigma[self.step_index]
            return sample - sigma * model_output
        return super().convert_model_output(model_output, *args, sample=sample, **kwargs)

    def multistep_uni_p_bh_update(
        self,
        model_output: torch.Tensor,
        *args,
        sample: torch.Tensor = None,
        order: int = None,
        **kwargs,
    ) -> torch.Tensor:
        if not self._fast_supported() or order not in (1, 2):
            return super().multistep_uni_p_bh_update(
                model_output,
                *args,
                sample=sample,
                order=order,
                **kwargs,
            )
        coeff = self._predictor[(self.step_index, order)]
        if order == 2 and (coeff.rk is None or coeff.rk == 0.0):
            return super().multistep_uni_p_bh_update(
                model_output,
                *args,
                sample=sample,
                order=order,
                **kwargs,
            )
        m0 = self.model_outputs[-1]
        x = sample
        result = coeff.a * x - coeff.b * m0
        if order == 2:
            m_prev = self.model_outputs[-2]
            result = result - coeff.c * coeff.rho0 * (m_prev - m0) / coeff.rk
        return result.to(x.dtype)

    def multistep_uni_c_bh_update(
        self,
        this_model_output: torch.Tensor,
        *args,
        last_sample: torch.Tensor = None,
        this_sample: torch.Tensor = None,
        order: int = None,
        **kwargs,
    ) -> torch.Tensor:
        if not self._fast_supported() or order not in (1, 2):
            return super().multistep_uni_c_bh_update(
                this_model_output,
                *args,
                last_sample=last_sample,
                this_sample=this_sample,
                order=order,
                **kwargs,
            )
        coeff = self._corrector[(self.step_index, order)]
        if order == 2 and (coeff.rk is None or coeff.rk == 0.0):
            return super().multistep_uni_c_bh_update(
                this_model_output,
                *args,
                last_sample=last_sample,
                this_sample=this_sample,
                order=order,
                **kwargs,
            )
        m0 = self.model_outputs[-1]
        x = last_sample
        result = coeff.a * x - coeff.b * m0
        correction = coeff.rho1 * (this_model_output - m0)
        if order == 2:
            m_prev = self.model_outputs[-2]
            correction = correction + coeff.rho0 * (m_prev - m0) / coeff.rk
        return (result - coeff.c * correction).to(x.dtype)


__all__ = ["Cosmos3UniPCScheduler"]
