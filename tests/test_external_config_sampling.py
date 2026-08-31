from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
import math

import pytest

from external_postprocess.campaign import derive_case_seed, expand_campaign
from external_postprocess.config import (
    Box,
    CANONICAL_GRADATIONS,
    CampaignConfig,
    ConfigError,
    Material,
    SamplingPolicy,
    convert_elastic_modulus,
    load_config,
)
from external_postprocess.size_sampling import (
    DiscreteFeasibilityError,
    SamplingToleranceError,
    StereologicalSectionError,
    diameter_from_particle_measure,
    feasible_count_interval,
    particle_measure_from_diameter,
    sample_bounded_measures,
    sample_case,
    stratified_elongated_indices,
)


def test_canonical_gradation_tables_match_g1_through_g4():
    assert tuple(CANONICAL_GRADATIONS) == ("G1", "G2", "G3", "G4")
    assert [len(CANONICAL_GRADATIONS[code]) for code in CANONICAL_GRADATIONS] == [
        4,
        4,
        5,
        4,
    ]
    for bins in CANONICAL_GRADATIONS.values():
        assert math.fsum(item.fraction for item in bins) == pytest.approx(1.0)
    assert CANONICAL_GRADATIONS["G1"][0].diameter_range == (50.0, 63.0)
    assert CANONICAL_GRADATIONS["G4"][-1].fraction == pytest.approx(0.17)


def test_material_conversion_is_explicit_and_physical_validation_is_strict():
    assert convert_elastic_modulus(35.0, "GPa") == pytest.approx(35000.0)
    assert convert_elastic_modulus(162000.0, "MPa", "GPa") == pytest.approx(162.0)
    with pytest.raises(ConfigError, match="physically admissible"):
        Material(35000.0, 0.5)
    with pytest.raises(ConfigError, match="unsupported stress unit"):
        convert_elastic_modulus(1.0, "psi")


def test_configuration_is_immutable_and_requires_explicit_3d_thickness():
    config = CampaignConfig.default()
    with pytest.raises(FrozenInstanceError):
        config.dimension = 3
    with pytest.raises(TypeError):
        config.coarse_aggregate["CA1"] = 0.5
    with pytest.raises(ConfigError, match="Lz must be supplied"):
        CampaignConfig.default(dimension=3)
    config_3d = CampaignConfig.default(dimension=3, Lz=50.0)
    json.dumps(config_3d.to_dict())
    assert config_3d.decisions["D1"] == "explicit_Lz_mm=50"
    with pytest.raises(ConfigError, match="exactly box.Lx=100"):
        CampaignConfig(
            **{
                **config.__dict__,
                "box": Box(10.0, 20.0),
            }
        )


def test_best_discrete_requires_explicit_tolerance():
    with pytest.raises(ConfigError, match="explicit sampling_tolerance"):
        CampaignConfig.default(sampling_policy="best_discrete")
    with pytest.raises(ConfigError, match="between 0 and 1"):
        CampaignConfig.default(
            sampling_policy="best_discrete", sampling_tolerance=1.1
        )


def test_resolved_configuration_json_round_trip_and_decision_audit(tmp_path):
    original = CampaignConfig.default(
        sampling_policy="best_discrete", sampling_tolerance=0.05
    )
    path = tmp_path / "campaign.json"
    path.write_text(json.dumps(original.to_dict()), encoding="utf-8")
    loaded = load_config(path)
    assert loaded.to_dict() == original.to_dict()
    assert set(loaded.decisions) == {f"D{index}" for index in range(1, 13)}
    assert loaded.decisions["D8"] == "nodal"
    assert loaded.decisions["D9"] == "provisional_all_dofs_natural_zero"
    assert loaded.shape_generation["face_count_range"] == (5, 10)
    assert loaded.shape_generation["regular_aspect_ratio_range"] == (1.0, 1.35)
    assert loaded.elongated_particles.enabled is False
    assert set(loaded.elongated_particles.fractions.values()) == {0.0}
    assert loaded.placement["max_attempts_per_particle"] == 2000


def test_irregular_shape_quality_constraints_are_validated_and_roundtrip():
    raw = CampaignConfig.default().to_dict()
    raw["shape_generation"].update(
        {
            "radial_jitter": 0.28,
            "minimum_irregularity": 0.12,
            "minimum_parallel_angle_degrees": 4.0,
            "minimum_radial_separation_ratio": 0.002,
        }
    )
    config = CampaignConfig.from_mapping(raw)

    assert config.shape_generation["minimum_irregularity"] == pytest.approx(0.12)
    assert config.shape_generation["minimum_parallel_angle_degrees"] == pytest.approx(4.0)
    assert config.shape_generation["minimum_radial_separation_ratio"] == pytest.approx(
        0.002
    )
    assert CampaignConfig.from_mapping(config.to_dict()).to_dict() == config.to_dict()

    raw["shape_generation"]["minimum_irregularity"] = -0.01
    with pytest.raises(ConfigError, match="minimum_irregularity"):
        CampaignConfig.from_mapping(raw)

    raw = CampaignConfig.default().to_dict()
    raw["shape_generation"]["minimum_parallel_angle_degrees"] = 90.0
    with pytest.raises(ConfigError, match="minimum_parallel_angle_degrees"):
        CampaignConfig.from_mapping(raw)

    raw = CampaignConfig.default().to_dict()
    raw["shape_generation"]["minimum_radial_separation_ratio"] = -0.001
    with pytest.raises(ConfigError, match="minimum_radial_separation_ratio"):
        CampaignConfig.from_mapping(raw)


def test_blue_noise_fire_configuration_is_resolved_immutable_and_roundtrippable():
    raw = CampaignConfig.default().to_dict()
    raw["placement"].update(
        {
            "backend": "blue_noise_fire",
            "fire": {"max_steps": 123, "dt_initial": 0.01, "dt_max": 0.1},
            "rotation": {"candidate_count": 7},
        }
    )
    config = CampaignConfig.from_mapping(raw)
    assert config.placement["backend"] == "blue_noise_fire"
    assert config.placement["fire"]["max_steps"] == 123
    assert config.placement["rotations"]["candidate_count"] == 7
    assert config.placement["blue_noise"]["initial_radius_scale"] == pytest.approx(0.55)
    with pytest.raises(TypeError):
        config.placement["fire"]["max_steps"] = 1
    assert CampaignConfig.from_mapping(config.to_dict()).to_dict() == config.to_dict()


def test_configuration_rejects_invalid_backend_and_misplaced_fire_settings():
    raw = CampaignConfig.default().to_dict()
    raw["placement"]["backend"] = "unknown"
    with pytest.raises(ConfigError, match="placement.backend"):
        CampaignConfig.from_mapping(raw)

    raw = CampaignConfig.default().to_dict()
    raw["placement"]["fire"] = {"max_steps": 10}
    with pytest.raises(ConfigError, match="require placement.backend"):
        CampaignConfig.from_mapping(raw)


def test_loader_rejects_implicit_policy_and_unknown_fields():
    raw = CampaignConfig.default().to_dict()
    del raw["sampling_policy"]
    with pytest.raises(ConfigError, match="explicit sampling policy"):
        CampaignConfig.from_mapping(raw)
    raw = CampaignConfig.default().to_dict()
    raw["typo"] = 1
    with pytest.raises(ConfigError, match=r"unknown field.*typo"):
        CampaignConfig.from_mapping(raw)


def test_loader_rejects_conflicting_audit_materials_and_boundary_schema():
    raw = CampaignConfig.default().to_dict()
    raw["decisions"]["D12"] = "best_discrete"
    with pytest.raises(ConfigError, match=r"decisions.D12.*conflicts"):
        CampaignConfig.from_mapping(raw)

    raw = CampaignConfig.default().to_dict()
    raw["materials"]["aggregate"] = dict(raw["materials"]["matrix"])
    with pytest.raises(ConfigError, match="material signatures.*must differ"):
        CampaignConfig.from_mapping(raw)

    raw = CampaignConfig.default().to_dict()
    raw["boundary_conditions"]["regions"] = [
        {"region": "BAD", "x": {"value": 0.0, "type": 1}}
    ]
    with pytest.raises(ConfigError, match=r"regions\[0\].*one of"):
        CampaignConfig.from_mapping(raw)


def test_campaign_expands_exactly_72_cases_in_canonical_order():
    cases = expand_campaign(CampaignConfig.default())
    assert len(cases) == 72
    assert len({case.case_id for case in cases}) == 72
    assert len({case.seed for case in cases}) == 72
    assert cases[0].case_id == "CA1_A2_G1_R01"
    assert cases[2].case_id == "CA1_A2_G1_R03"
    assert cases[3].case_id == "CA1_A2_G2_R01"
    assert cases[-1].case_id == "CA4_A3_G4_R03"


def test_sha256_case_seed_is_stable_and_sensitive_to_every_factor():
    seed = derive_case_seed(20260824, "CA1", "A2", "G1", 1)
    assert seed == 7259952857075019525
    assert seed == derive_case_seed(20260824, "CA1", "A2", "G1", 1)
    assert seed != derive_case_seed(20260824, "CA1", "A2", "G1", 2)
    assert seed != derive_case_seed(20260825, "CA1", "A2", "G1", 1)


@pytest.mark.parametrize("dimension", [2, 3])
def test_measure_and_diameter_round_trip(dimension):
    for diameter in (4.75, 12.5, 50.0):
        measure = particle_measure_from_diameter(diameter, dimension)
        assert diameter_from_particle_measure(measure, dimension) == pytest.approx(
            diameter, rel=2.0e-15
        )


def test_feasible_count_interval_detects_documented_2d_impossibility():
    interval = feasible_count_interval(300.0, 50.0, 63.0, 2)
    assert tuple(interval) == (1, 0)
    assert not interval.feasible
    feasible = feasible_count_interval(600.0, 19.0, 25.0, 2)
    assert feasible.feasible
    assert tuple(feasible) == (2, 2)


def test_bounded_measure_sampling_is_exact_reproducible_and_seeded():
    args = (5, 1800.0, 12.5, 25.0, 2)
    first = sample_bounded_measures(*args, seed=1234)
    second = sample_bounded_measures(*args, seed=1234)
    different = sample_bounded_measures(*args, seed=1235)
    assert first == second
    assert first != different
    assert math.fsum(first) == pytest.approx(1800.0, rel=2.0e-15)
    diameters = [diameter_from_particle_measure(item, 2) for item in first]
    assert all(12.5 <= item <= 25.0 for item in diameters)
    assert len(set(first)) > 1


def test_stratified_elongated_selection_meets_global_and_per_bin_quotas():
    strata = ["large"] * 10 + ["middle"] * 10 + ["small"] * 5
    selected = stratified_elongated_indices(strata, 0.30, seed=99)
    assert len(selected) == 8  # Entero más cercano a 7.5.
    by_stratum = {
        name: sum(index in selected for index, value in enumerate(strata) if value == name)
        for name in {"large", "middle", "small"}
    }
    assert by_stratum == {"large": 3, "middle": 3, "small": 2}
    assert selected == stratified_elongated_indices(strata, 0.30, seed=99)


def test_strict_measure_fails_before_sampling_impossible_g1_case():
    config = CampaignConfig.default(sampling_policy=SamplingPolicy.STRICT_MEASURE)
    case = expand_campaign(config)[0]
    with pytest.raises(
        DiscreteFeasibilityError, match=r"CA1_A2_G1_R01.*50-63.*count interval"
    ):
        sample_case(config, case)


def test_best_discrete_is_bounded_reproducible_and_descending():
    config = CampaignConfig.default(
        sampling_policy=SamplingPolicy.BEST_DISCRETE,
        sampling_tolerance=0.05,
    )
    case = expand_campaign(config)[0]
    first = sample_case(config, case)
    second = sample_case(config, case)
    assert first == second
    assert first.report.target_measure == pytest.approx(6000.0)
    assert first.report.achieved_measure == pytest.approx(5700.0)
    assert first.report.gradation_normalized_absolute_error == pytest.approx(0.05)
    assert tuple(item.placement_order for item in first.inclusions) == tuple(
        range(1, len(first.inclusions) + 1)
    )
    assert [item.diameter for item in first.inclusions] == sorted(
        (item.diameter for item in first.inclusions), reverse=True
    )
    assert first.report.target_elongated_fraction == 0.0
    assert sum(item.elongated for item in first.inclusions) == 0
    assert all(item.target_aspect_ratio is None for item in first.inclusions)


def test_elongated_mode_can_only_be_reenabled_explicitly():
    raw = CampaignConfig.default(
        sampling_policy="best_discrete", sampling_tolerance=0.05
    ).to_dict()
    raw["elongated_particles"].update(
        {"enabled": True, "A1": 0.10, "A2": 0.20, "A3": 0.30}
    )
    raw["decisions"]["D2"] = "particle_count"
    raw["decisions"]["D3"] = 4.0
    config = CampaignConfig.from_mapping(raw)
    sample = sample_case(config, expand_campaign(config)[0])
    assert config.elongated_particles.enabled is True
    assert sum(item.elongated for item in sample.inclusions) == round(
        len(sample.inclusions) * 0.2
    )


def test_best_discrete_honors_tolerance_gate():
    config = CampaignConfig.default(
        sampling_policy="best_discrete", sampling_tolerance=0.049
    )
    with pytest.raises(SamplingToleranceError, match="exceeds sampling_tolerance"):
        sample_case(config, expand_campaign(config)[0])


def test_stereological_section_requires_lz_and_samples_generating_volume():
    with pytest.raises(ConfigError, match=r"requires box.Lz"):
        CampaignConfig.default(sampling_policy="stereological_section")
    config = CampaignConfig.default(
        sampling_policy="stereological_section",
        Lz=300.0,
    )
    sampled = sample_case(config, expand_campaign(config)[0])
    assert sampled.report.dimension == 3
    assert sampled.report.policy == "stereological_section"
    assert config.decisions["D1"] == "explicit_generation_Lz_mm=300"
