"""ASE and PyTorch / Delta-ML differentiable potential interfaces."""

from __future__ import annotations

from typing import Any, Optional, Sequence

from . import _core
from .io import from_ase


class MopacASECalculator:
    """Drop-in ASE Calculator wrapper using the native Rust ``mopac_py`` SCF/gradient engine."""

    def __init__(
        self,
        method: str = "PM6",
        use_nddo: bool = True,
        cosmo_eps: Optional[float] = None,
        alpb: bool = False,
        gb: bool = False,
        solvent_eps: float = 78.4,
        dispersion: Optional[str] = None,
        h_bonds: bool = False,
        use_gpu: bool = False,
        charge: int = 0,
        n_threads: Optional[int] = None,
    ) -> None:
        self.method = method
        self.use_nddo = use_nddo
        self.cosmo_eps = cosmo_eps
        self.alpb = alpb
        self.gb = gb
        self.solvent_eps = solvent_eps
        self.dispersion = dispersion
        self.h_bonds = h_bonds
        self.use_gpu = use_gpu
        self.charge = int(charge)
        self.n_threads = n_threads
        self.results: dict[str, Any] = {}

    def calculate(
        self,
        atoms: Any = None,
        properties: Sequence[str] = ("energy", "forces"),
        system_changes: Sequence[str] = (),
    ) -> dict[str, Any]:
        del properties, system_changes
        import numpy as np

        z = [int(a) for a in atoms.get_atomic_numbers()]
        coords = [[float(c[0]), float(c[1]), float(c[2])] for c in atoms.get_positions()]
        res = _core.calculate(
            z,
            coords,
            method=self.method,
            cosmo_eps=self.cosmo_eps,
            dispersion=self.dispersion,
            h_bonds=self.h_bonds,
            use_nddo=self.use_nddo,
            use_gpu=self.use_gpu,
            charge=self.charge,
            alpb=self.alpb,
            gb=self.gb,
            solvent_eps=self.solvent_eps,
            n_threads=self.n_threads,
        )
        grads = np.asarray(res.gradients_ev_angstrom, dtype=np.float64)
        self.results = {
            "energy": float(res.total_energy_ev),
            "free_energy": float(res.total_energy_ev),
            "forces": -grads,
            "charges": np.asarray(res.mulliken_charges, dtype=np.float64),
            "dipole": np.asarray(res.dipole_debye[:3], dtype=np.float64) * 0.20819434,
        }
        return self.results

    def get_potential_energy(self, atoms: Any, force_consistent: bool = False) -> float:
        del force_consistent
        return float(self.calculate(atoms)["energy"])

    def get_forces(self, atoms: Any) -> Any:
        return self.calculate(atoms)["forces"]


class _LazyTorchAutograd:
    """Factory creating PyTorch autograd Function bound to MOPAC_RS analytical gradients."""

    _fn_cls = None

    @classmethod
    def get(cls):
        if cls._fn_cls is not None:
            return cls._fn_cls
        import torch

        class _MopacAutogradFn(torch.autograd.Function):
            @staticmethod
            def forward(
                ctx: Any,
                atomic_numbers: Any,
                coords: Any,
                method: str,
                use_nddo: bool,
                cosmo_eps: Optional[float],
                alpb: bool,
                gb: bool,
                solvent_eps: float,
                dispersion: Optional[str],
                h_bonds: bool,
                charge: int,
                use_gpu: bool,
            ) -> Any:
                import numpy as np

                z_list = [int(z) for z in atomic_numbers.detach().cpu().tolist()]
                c_list = coords.detach().cpu().to(torch.float64).tolist()
                res = _core.calculate(
                    z_list,
                    c_list,
                    method=method,
                    cosmo_eps=cosmo_eps,
                    dispersion=dispersion,
                    h_bonds=h_bonds,
                    use_nddo=use_nddo,
                    use_gpu=use_gpu,
                    charge=int(charge),
                    compute_gradients=bool(coords.requires_grad),
                    alpb=alpb,
                    gb=gb,
                    solvent_eps=solvent_eps,
                )
                grads_np = np.asarray(res.gradients_ev_angstrom, dtype=np.float64)
                grads_tensor = torch.as_tensor(
                    grads_np, dtype=coords.dtype, device=coords.device
                )
                ctx.save_for_backward(grads_tensor)
                return torch.tensor(
                    res.total_energy_ev, dtype=coords.dtype, device=coords.device
                )

            @staticmethod
            def backward(ctx: Any, grad_output: Any) -> tuple[Any, ...]:
                (grads_tensor,) = ctx.saved_tensors
                return (
                    None,
                    grad_output * grads_tensor,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )

        cls._fn_cls = _MopacAutogradFn
        return _MopacAutogradFn


class MopacEnergyFunction:
    """Stateless callable wrapper exposing PyTorch ``apply`` with analytical QM gradients."""

    @staticmethod
    def apply(
        atomic_numbers: Any,
        coords: Any,
        method: str = "PM6",
        use_nddo: bool = True,
        cosmo_eps: Optional[float] = None,
        alpb: bool = False,
        gb: bool = False,
        solvent_eps: float = 78.4,
        dispersion: Optional[str] = None,
        h_bonds: bool = False,
        charge: int = 0,
        use_gpu: bool = False,
    ) -> Any:
        fn = _LazyTorchAutograd.get()
        return fn.apply(
            atomic_numbers,
            coords,
            method,
            use_nddo,
            cosmo_eps,
            alpb,
            gb,
            solvent_eps,
            dispersion,
            h_bonds,
            charge,
            use_gpu,
        )


class MopacPotential:
    """Differentiable PyTorch module / ML baseline potential backed by ``mopac_py``."""

    def __init__(
        self,
        method: str = "PM6",
        use_nddo: bool = True,
        cosmo_eps: Optional[float] = None,
        alpb: bool = False,
        gb: bool = False,
        solvent_eps: float = 78.4,
        dispersion: Optional[str] = None,
        h_bonds: bool = False,
        charge: int = 0,
        use_gpu: bool = False,
    ) -> None:
        self.method = method
        self.use_nddo = use_nddo
        self.cosmo_eps = cosmo_eps
        self.alpb = alpb
        self.gb = gb
        self.solvent_eps = solvent_eps
        self.dispersion = dispersion
        self.h_bonds = h_bonds
        self.charge = int(charge)
        self.use_gpu = use_gpu

    def forward(
        self, atomic_numbers: Any, coords: Any, charge: Optional[int] = None
    ) -> Any:
        return MopacEnergyFunction.apply(
            atomic_numbers,
            coords,
            self.method,
            self.use_nddo,
            self.cosmo_eps,
            self.alpb,
            self.gb,
            self.solvent_eps,
            self.dispersion,
            self.h_bonds,
            self.charge if charge is None else int(charge),
            self.use_gpu,
        )

    def __call__(
        self, atomic_numbers: Any, coords: Any, charge: Optional[int] = None
    ) -> Any:
        return self.forward(atomic_numbers, coords, charge=charge)


__all__ = (
    "MopacASECalculator",
    "MopacEnergyFunction",
    "MopacPotential",
    "from_ase",
)
