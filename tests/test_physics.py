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


def test_celula_severson_carga_rapida_com_qv(tmp_path, monkeypatch):
    """Célula do Severson: entrega perto de 1,07 Ah a 4C, a capacidade por ciclo (Ah/2) bate
    com a da curva salva e a curva Q(V) sai na grade do Qdlin."""
    import numpy as np

    import degrada.physics.run as run
    from degrada.physics import SEVERSON_CELL
    from degrada.physics.parameters import CURRENT_LAM_KEY

    pybamm.set_logging_level("ERROR")
    monkeypatch.setattr(run, "CACHE", tmp_path)
    sc = Scenario("t", "lfp", "fastcharge", 30, 3, c1=5.4, soc1=0.4, c2=3.6, discharge_C=4.0)
    ov = {**SEVERSON_CELL, CURRENT_LAM_KEY: 3e-10}
    df = simulate(sc, mechanisms=("SEI", "plating", "LAM"), overrides=ov, nominal_capacity_Ah=1.1,
                  save_every=1, qv_cycles=(2,))
    assert abs(df["cycle_capacity_Ah"].iloc[1] - 1.07) < 0.02
    assert abs(df["cycle_capacity_Ah"].iloc[1] - df["discharge_capacity_Ah"].iloc[1]) < 1e-3
    qv = df.attrs["qv"][2]
    assert qv.shape == run.QV_GRID.shape and abs(qv.max() - df["cycle_capacity_Ah"].iloc[1]) < 0.01
    # a perda de material ativo proporcional à corrente só tira material
    assert (df["LAM_ne_pct"].diff().dropna() >= -1e-9).all()
    # do cache volta igual, com a curva
    df2 = simulate(sc, mechanisms=("SEI", "plating", "LAM"), overrides=ov, nominal_capacity_Ah=1.1,
                   save_every=1, qv_cycles=(2,))
    assert np.allclose(df2.attrs["qv"][2], qv)
