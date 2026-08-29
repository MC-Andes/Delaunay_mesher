from types import SimpleNamespace

import pytest

from external_postprocess.neper_container_generation import (
    NeperContainerGenerationError,
    build_balanced_container_plan,
    build_neper_container_command,
    generate_neper_container_tessellation,
)


def _items(*volumes):
    return tuple(SimpleNamespace(target_measure=value) for value in volumes)


def test_balanced_targets_sum_rectangular_box_and_contain_every_particle():
    plan = build_balanced_container_plan(
        _items(500.0, 10.0, 1.0),
        (10.0, 20.0, 10.0),
        maximum_nominal_scale=0.9,
    )

    assert sum(plan.targets) == pytest.approx(2000.0)
    assert all(
        target > particle
        for target, particle in zip(plan.targets, plan.particle_measures)
    )
    assert plan.targets[0] == pytest.approx(plan.gamma * 500.0)
    assert plan.targets[1] == pytest.approx(plan.targets[2])
    assert plan.maximum_nominal_scale == 0.9


def test_balanced_targets_are_deterministic_and_reject_infeasible_margin():
    first = build_balanced_container_plan(_items(600.0, 600.0), (10, 20, 10))
    second = build_balanced_container_plan(_items(600.0, 600.0), (10, 20, 10))
    assert first == second

    with pytest.raises(NeperContainerGenerationError, match="leaves no volume"):
        build_balanced_container_plan(
            _items(600.0, 600.0),
            (10, 20, 10),
            maximum_nominal_scale=0.8,
        )


def test_neper_command_uses_rectangular_cube_and_reproducible_files(tmp_path):
    targets = tmp_path / "targets.txt"
    ids = tmp_path / "ids.txt"
    command = build_neper_container_command(
        "/opt/neper",
        cell_count=480,
        box=(100.0, 200.0, 100.0),
        seed=1234,
        target_file=targets,
        id_file=ids,
        maximum_iterations=321,
    )

    assert command[command.index("-domain") + 1] == "cube(100,200,100)"
    assert command[command.index("-n") + 1] == "480"
    assert command[command.index("-id") + 1] == "1234"
    assert command[command.index("-morpho") + 1] == "size:file(targets.txt)"
    assert "id:file(ids.txt)" in command[command.index("-morphooptiini") + 1]
    assert command[command.index("-morphooptialgomaxiter") + 1] == "321"


def test_generator_resolves_relative_neper_before_changing_directory(
    tmp_path, monkeypatch
):
    executable = tmp_path / "bin/neper"
    executable.parent.mkdir()
    executable.write_text("test executable\n", encoding="utf-8")
    workdir = tmp_path / "work"
    monkeypatch.chdir(tmp_path)

    def fake_run(command, *, cwd, **_kwargs):
        assert command[0] == str(executable.resolve())
        (cwd / "container_tessellation.tess").write_text(
            "synthetic tess\n", encoding="utf-8"
        )
        return SimpleNamespace(returncode=0, stdout="synthetic Neper log\n")

    monkeypatch.setattr(
        "external_postprocess.neper_container_generation.subprocess.run", fake_run
    )

    result = generate_neper_container_tessellation(
        _items(10.0, 10.0),
        (10.0, 20.0, 10.0),
        123,
        workdir,
        neper="bin/neper",
    )

    assert result.tessellation.is_file()
    assert result.command[0] == str(executable.resolve())
