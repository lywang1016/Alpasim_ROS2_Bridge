from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.config_store import ConfigStore

from conftest import batch, SCENE_A
from types import SimpleNamespace as NS


def test_real_hydra_accepts_explicit_paths_spaces_and_single_rollout(tmp_path, request):
    config_dir = Path(request.config.getoption("--alpasim-config-dir")).resolve()
    assert (
        config_dir.is_dir()
    ), f"Provide --alpasim-config-dir for this checkout: {config_dir}"
    ConfigStore.instance().store(name="config_schema", node={})
    work = tmp_path / "paths with spaces"
    args = NS(
        alpasim_root=Path("/repo with spaces/alpasim"),
        driver_address="172.18.0.1:6789",
        n_sim_steps=200,
    )
    command = batch.wizard_command(args, scene_id=SCENE_A, work=work)
    overrides = command[command.index("alpasim_wizard") + 1 :]
    overrides = [v for v in overrides if not v.startswith("hydra.run.dir=")]
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name="base_config", overrides=overrides)
    assert cfg.wizard.log_dir == str(work / "wizard-log")
    assert list(cfg.scenes.scene_ids) == [SCENE_A]
    assert list(cfg.scenes.scenes_csv) == [str(work / "candidate-scenes.csv")]
    assert cfg.scenes.scene_cache == str(work / "nre-artifacts")
    assert cfg.runtime.simulation_config.control_timestep_us == 100_000
    assert cfg.runtime.simulation_config.realtime_factor == 1.0
    assert cfg.runtime.simulation_config.n_rollouts == 1
    assert len(cfg.runtime.simulation_config.cameras) == 4
    assert cfg.runtime.simulation_config.force_gt_duration_us == 3_000_000
    assert all(
        cfg.runtime.endpoints[name].n_concurrent_rollouts == 1
        for name in ("renderer", "driver", "physics", "controller")
    )
