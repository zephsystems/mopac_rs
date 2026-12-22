"""Run with the project Python and the sibling Campaign 1 data and runner."""
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "validaciones_hito02/campana1_s66_l7"))
import run_campaign1 as campaign


def main():
    cases = {
        "s66": ("WaterWater", "PeptidePeptide", "UracilUracilBP", "BenzeneBenzenepipi", "PentanePentane"),
        "l7": ("c2c2pd", "gcgc", "phe"),
    }
    methods = ("PM6", "PM7", "PM6-D3H4")
    maxima = dict.fromkeys(methods, 0.0)
    iterations = {}
    with tempfile.TemporaryDirectory() as tmp:
        for dataset, names in cases.items():
            data = campaign.REFDATA
            reactions = {r.name: r for r in campaign.parse_din(data / f"10_din/{dataset}.din")}
            for name in names:
                for method in methods:
                    delta = 0.0
                    for coeff, stem in reactions[name].terms:
                        path = data / f"20_{dataset}/{stem}.xyz"
                        z, coords, charge = campaign.load_xyz(path)
                        d3 = method == "PM6-D3H4"
                        result = campaign.mopac_py.calculate(
                            z, coords, charge=charge, method="PM6" if d3 else method,
                            dispersion=method if d3 else None, h_bonds=d3,
                            use_nddo=True, max_iter=200, energy_tol_ev=1e-9,
                            density_tol=1e-8, compute_gradients=False,
                        )
                        if not result.converged:
                            raise RuntimeError(f"{method} failed on {path}")
                        if stem == "phe":
                            iterations[method] = result.scf_iterations
                        reference, _ = campaign.run_openmopac_1scf(path, method, Path(tmp))
                        delta += coeff * (result.heat_of_formation_kcal - reference)
                    if not math.isfinite(delta):
                        raise ValueError(f"Invalid energy for {name} {method}")
                    maxima[method] = max(maxima[method], abs(delta))
                    print(f"{name:20} {method:10} {delta:+.6f} kcal/mol", flush=True)
    print("Maximum absolute errors", maxima)
    print("phe iterations", iterations)
    return int(max(maxima.values()) > 0.05 or any(
        not 1 <= iterations.get(method, 0) <= 30 for method in methods
    ))


if __name__ == "__main__":
    sys.exit(main())
