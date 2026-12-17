import pybamm

from degrada.physics import Scenario, degradation_options, lfp_prada, simulate


def test_lfp_has_degradation_parameters():
    pv = lfp_prada(1.1)
    assert pv["Nominal cell capacity [A.h]"] == 1.1
    assert "SEI solvent diffusivity [m2.s-1]" in pv.keys()


def test_options_lfp_no_positive_mechanics():
    o = degradation_options("lfp")
    assert o["particle mechanics"][1] == "none"


def test_short_simulation_runs(tmp_path, monkeypatch):
    pybamm.set_logging_level("ERROR")
    import degrada.physics.run as run
    monkeypatch.setattr(run, "CACHE", tmp_path)
    df = simulate(Scenario("t", "lfp", "cycle", 25, 3), save_every=1)
    assert len(df) == 3
    assert (df["soh"] <= 1.0 + 1e-9).all()
    assert df["status"].iloc[0] == "ok"
