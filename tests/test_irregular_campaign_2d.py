import hashlib
from pathlib import Path

import pytest

from external_postprocess.campaign import expand_campaign
from external_postprocess.config import CampaignConfig, ConfigError, load_config
from external_postprocess.irregular_campaign import (
    OFFICIAL_CAMPAIGN_RELATIVE as OFFICIAL_CAMPAIGN_3D,
)
from external_postprocess.irregular_campaign_2d import (
    CAMPAIGN_DIMENSION,
    EXPECTED_CASE_COUNT,
    OFFICIAL_CAMPAIGN_RELATIVE,
    PAIRED_TOTAL_CASE_COUNT,
    PRODUCTION_CONFIG_RELATIVE,
    PRODUCTION_CONFIG_SHA256,
    REPORT_CASE_NAMESPACE,
    namespaced_case_id,
)


REPOSITORY = Path(__file__).resolve().parents[1]
SHARED_KEYS = (
    "master_seed",
    "units",
    "materials",
    "coarse_aggregate",
    "elongated_particles",
    "gradations",
    "scenarios",
    "replicates",
    "sampling_policy",
    "sampling_tolerance",
    "topology_profile",
    "shape_generation",
)


def test_irregular_2d_identity_uses_a_new_official_root_and_exact_config_hash():
    config_path = REPOSITORY / PRODUCTION_CONFIG_RELATIVE

    assert CAMPAIGN_DIMENSION == 2
    assert EXPECTED_CASE_COUNT == 72
    assert PAIRED_TOTAL_CASE_COUNT == 144
    assert REPORT_CASE_NAMESPACE == "2d"
    assert str(OFFICIAL_CAMPAIGN_RELATIVE) == (
        "output/external_campaign_2d_randomized_v3_irregular"
    )
    assert OFFICIAL_CAMPAIGN_RELATIVE != OFFICIAL_CAMPAIGN_3D
    assert hashlib.sha256(config_path.read_bytes()).hexdigest() == PRODUCTION_CONFIG_SHA256


def test_direct_2d_and_3d_matrices_have_identical_case_ids_seeds_and_shared_contract():
    config_2d = load_config(REPOSITORY / PRODUCTION_CONFIG_RELATIVE)
    config_3d = load_config(
        REPOSITORY
        / "examples/external_campaign_irregular_3d_w100_pybullet_sqp_exact.json"
    )
    cases_2d = expand_campaign(config_2d)
    cases_3d = expand_campaign(config_3d)

    assert len(cases_2d) == len(cases_3d) == EXPECTED_CASE_COUNT
    assert [(case.case_id, case.seed) for case in cases_2d] == [
        (case.case_id, case.seed) for case in cases_3d
    ]
    resolved_2d = config_2d.to_dict()
    resolved_3d = config_3d.to_dict()
    contract_2d = {key: resolved_2d[key] for key in SHARED_KEYS}
    contract_3d = {key: resolved_3d[key] for key in SHARED_KEYS}
    for contract in (contract_2d, contract_3d):
        shape_generation = dict(contract["shape_generation"])
        shape_generation.pop("polyhedron_strategy", None)
        contract["shape_generation"] = shape_generation
    assert contract_2d == contract_3d
    assert resolved_3d["shape_generation"]["polyhedron_strategy"] == (
        "compact_chamfered_cube"
    )
    assert resolved_2d["placement"]["backend"] == "irregular_slot_2d"


def test_irregular_slot_backend_is_rejected_for_3d() -> None:
    config = load_config(REPOSITORY / PRODUCTION_CONFIG_RELATIVE).to_dict()
    config["dimension"] = 3
    config["box"]["Lz"] = 100.0
    config["boundary_conditions"]["default"]["z"] = {
        "value": 0.0,
        "type": 2,
    }
    config["decisions"]["D1"] = "explicit_Lz_mm=100"

    with pytest.raises(ConfigError, match="only for dimension=2"):
        CampaignConfig.from_mapping(config)


def test_global_report_namespace_does_not_change_case_identity():
    case_id = "CA4_A3_G4_R03"

    assert namespaced_case_id(case_id) == "2d:CA4_A3_G4_R03"
    assert case_id == "CA4_A3_G4_R03"
