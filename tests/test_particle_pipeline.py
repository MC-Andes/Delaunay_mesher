from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import neper_delaunay
import particle_pipeline
from neper_delaunay import PipelineError, build_parser
from particle_geometry import ConvexCell


def _gradation(path: Path) -> Path:
    path.write_text(
        "diameter_in,particle_volume_percent\n0.2,100\n", encoding="utf-8"
    )
    return path


def test_historical_model_defaults_are_unchanged():
    args = build_parser().parse_args([])
    assert args.model == "tessellation"
    assert args.spatial_dimension == 3
    assert args.particle_fraction == 0.5
    assert args.gradation_tolerance == 0.01
    assert args.cells == 100
    assert args.dimensions == (1.0, 1.0, 1.0)
    assert args.mesher == "both"
    assert args.container_strategy == "direct"
    assert args.continuation_initial_step == pytest.approx(0.10)
    assert args.continuation_min_step == pytest.approx(0.00625)
    assert args.balanced_maximum_scale == pytest.approx(0.95)
    assert args.container_stage_maxiter == 10000
    assert args.minimum_feature_ratio == pytest.approx(0.05)
    assert args.resume_container_search is None


def test_run_pipeline_branches_before_historical_validation(
    monkeypatch: pytest.MonkeyPatch,
):
    args = build_parser().parse_args(
        [
            "--model",
            "particle-matrix",
            "--particle-count",
            "1",
            "--gradation-file",
            "gradation.csv",
            "--mesher",
            "none",
            "--quality-threshold",
            "-1",
            "--mesh-size",
            "-1",
        ]
    )
    expected = {"valid": True, "model": "particle-matrix"}
    monkeypatch.setattr(
        particle_pipeline, "run_particle_matrix_pipeline", lambda received: expected
    )
    assert neper_delaunay.run_pipeline(args) is expected


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--gradation-file", "sizes.csv"], "--particle-count"),
        (["--particle-count", "10"], "--gradation-file"),
        (
            [
                "--particle-count",
                "10",
                "--gradation-file",
                "sizes.csv",
                "--mesher",
                "neper",
            ],
            "none o --mesher gmsh",
        ),
        (
            [
                "--particle-count",
                "10",
                "--gradation-file",
                "sizes.csv",
                "--inclusion-count",
                "2",
                "--mesher",
                "none",
            ],
            "no se pueden combinar",
        ),
        (
            [
                "--particle-count",
                "10",
                "--gradation-file",
                "sizes.csv",
                "--dimensions",
                "2",
                "2",
                "2",
                "--mesher",
                "none",
            ],
            "--dimensions no se usa",
        ),
        (
            [
                "--particle-count",
                "10",
                "--gradation-file",
                "sizes.csv",
                "--max-volume-difference",
                "inf",
                "--mesher",
                "none",
            ],
            "fraccion finita",
        ),
        (
            [
                "--particle-count",
                "10",
                "--gradation-file",
                "sizes.csv",
                "--container-strategy",
                "continuation",
                "--continuation-initial-step",
                "0.05",
                "--continuation-min-step",
                "0.1",
                "--mesher",
                "none",
            ],
            "no puede exceder",
        ),
        (
            [
                "--particle-count",
                "10",
                "--gradation-file",
                "sizes.csv",
                "--minimum-feature-ratio",
                "1",
                "--mesher",
                "none",
            ],
            "--minimum-feature-ratio",
        ),
        (
            [
                "--particle-count",
                "10",
                "--gradation-file",
                "sizes.csv",
                "--balanced-maximum-scale",
                "1",
                "--mesher",
                "none",
            ],
            "balanced-maximum-scale",
        ),
        (
            [
                "--particle-count",
                "10",
                "--gradation-file",
                "sizes.csv",
                "--container-stage-maxiter",
                "0",
                "--mesher",
                "none",
            ],
            "container-stage-maxiter",
        ),
        (
            [
                "--particle-count",
                "10",
                "--gradation-file",
                "sizes.csv",
                "--resume-container-search",
                "previous",
                "--mesher",
                "none",
            ],
            "solo se admite",
        ),
        (
            [
                "--particle-count",
                "10",
                "--gradation-file",
                "sizes.csv",
                "--max-volume-difference",
                "1",
                "--mesher",
                "none",
            ],
            "fraccion finita",
        ),
    ],
)
def test_particle_matrix_argument_contract(arguments, message):
    args = build_parser().parse_args(["--model", "particle-matrix", *arguments])
    with pytest.raises(PipelineError, match=message):
        particle_pipeline._validate_arguments(args)


def _fake_rectangle_topology(width: float = 2.0):
    vertices = {
        1: SimpleNamespace(coordinates=(0.0, 0.0, 0.0)),
        2: SimpleNamespace(coordinates=(width, 0.0, 0.0)),
        3: SimpleNamespace(coordinates=(width, 1.0, 0.0)),
        4: SimpleNamespace(coordinates=(0.0, 1.0, 0.0)),
    }
    edges = {
        1: SimpleNamespace(vertex_ids=(1, 2)),
        2: SimpleNamespace(vertex_ids=(2, 3)),
        3: SimpleNamespace(vertex_ids=(3, 4)),
        4: SimpleNamespace(vertex_ids=(4, 1)),
    }
    cell = SimpleNamespace(
        measure=width,
        centroid=(width / 2.0, 0.5, 0.0),
        bbox=((0.0, 0.0, 0.0), (width, 1.0, 0.0)),
        vertex_ids=(1, 2, 3, 4),
        edge_ids=(1, 2, 3, 4),
        face_ids=(1,),
    )
    return SimpleNamespace(
        dimension=2, vertices=vertices, edges=edges, cells={1: cell}
    )


def test_candidate_shape_rejects_regular_square_and_accepts_irregular_rectangle():
    square = particle_pipeline._candidate_shape_report(
        _fake_rectangle_topology(1.0), 1.0
    )
    rectangle = particle_pipeline._candidate_shape_report(
        _fake_rectangle_topology(2.0), 2.0
    )

    assert not square["valid"]
    assert square["geometrically_regular_cell_ids"] == [1]
    assert rectangle["valid"]


def test_stcell_parser_and_topology_cross_check(tmp_path: Path):
    path = tmp_path / "candidate.stcell"
    path.write_text("1 2 4 1 0.5\n", encoding="utf-8")
    statistics = particle_pipeline._read_stcell(path, 2)
    report = particle_pipeline._stcell_cross_check(
        _fake_rectangle_topology(2.0), statistics, 2.0
    )

    assert report["valid"]
    assert report["maximum_measure_relative_error"] == pytest.approx(0.0)
    assert report["maximum_centroid_error_relative_to_domain_side"] == pytest.approx(
        0.0
    )


@pytest.mark.parametrize(
    "row",
    ["", "1 2 4 1", "x 2 4 1 0.5", "1 nan 4 1 0.5", "1 -2 4 1 0.5"],
)
def test_stcell_parser_rejects_invalid_rows(tmp_path: Path, row: str):
    path = tmp_path / "candidate.stcell"
    path.write_text(row + "\n", encoding="utf-8")
    with pytest.raises(PipelineError, match="stcell"):
        particle_pipeline._read_stcell(path, 2)


def test_stcell_parser_preserves_null_cells_for_diagnostics(tmp_path: Path):
    path = tmp_path / "candidate.stcell"
    path.write_text("1 0 0 1 0.5\n", encoding="utf-8")
    statistics = particle_pipeline._read_stcell(path, 2)

    assert statistics[1]["measure"] == 0.0
    assert statistics[1]["entity_count"] == 0


def test_warm_start_command_uses_explicit_coordinates_weights_and_ids(
    tmp_path: Path,
):
    gradation = _gradation(tmp_path / "gradation.csv")
    plan = particle_pipeline.build_particle_model_plan(
        gradation,
        spatial_dimension=2,
        particle_count=1,
        particle_fraction=0.5,
    )
    source = tmp_path / "source.tess"
    coordinates = tmp_path / "coordinates.txt"
    weights = tmp_path / "weights.txt"
    ids = tmp_path / "ids.txt"
    targets = tmp_path / "targets.txt"

    command = particle_pipeline._neper_container_command(
        Path("/fake/neper"),
        plan=plan,
        seed=123,
        base="warm",
        target_file=targets,
        id_file=ids,
        source_tessellation=source,
        coordinate_file=coordinates,
        weight_file=weights,
        degrees="w",
        maximum_iterations=1,
    )
    initialization = command[command.index("-morphooptiini") + 1]

    assert f"coo:file({coordinates.resolve()})" in initialization
    assert f"weight:file({weights.resolve()})" in initialization
    assert f"id:file({ids.name})" in initialization
    assert initialization != f"file({source.resolve()})"


def test_changing_container_attempts_preserves_mixture_and_seed_prefix():
    plan = particle_pipeline.build_particle_model_plan(
        Path("examples/gradation_case_001.csv"),
        spatial_dimension=3,
        particle_count=100,
        particle_fraction=0.5,
        gradation_tolerance=0.06,
        seed=20260824,
    )
    mixture_before = tuple(item.class_id for item in plan.instances)
    one_attempt = particle_pipeline._candidate_seeds(plan, 1)
    four_attempts = particle_pipeline._candidate_seeds(plan, 4)

    assert four_attempts[:1] == one_attempt
    assert tuple(item.class_id for item in plan.instances) == mixture_before


def test_pipeline_failure_writes_finite_partial_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    gradation = _gradation(tmp_path / "gradation.csv")
    outdir = tmp_path / "failed"
    args = build_parser().parse_args(
        [
            "--model",
            "particle-matrix",
            "--spatial-dimension",
            "2",
            "--particle-count",
            "1",
            "--gradation-file",
            str(gradation),
            "--mesher",
            "none",
            "--container-strategy",
            "continuation",
            "--outdir",
            str(outdir),
        ]
    )
    monkeypatch.setattr(particle_pipeline, "find_executable", lambda _: Path("/fake/neper"))

    def fail_containers(**kwargs):
        raise PipelineError("fallo sintetico de continuacion")

    monkeypatch.setattr(particle_pipeline, "_generate_containers", fail_containers)
    with pytest.raises(PipelineError, match="fallo sintetico"):
        particle_pipeline.run_particle_matrix_pipeline(args)

    text = (outdir / "summary.json").read_text(encoding="utf-8")
    report = json.loads(text)
    assert report["valid"] is False
    assert report["partial"] is True
    assert report["status"] == "failed"
    assert report["derived_configuration"]["integer_counts"] == [1]
    assert "NaN" not in text and "Infinity" not in text


def test_continuation_reports_last_valid_lambda_when_minimum_step_is_reached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    gradation = _gradation(tmp_path / "gradation.csv")
    plan = particle_pipeline.build_particle_model_plan(
        gradation,
        spatial_dimension=2,
        particle_count=1,
        particle_fraction=0.5,
    )
    outdir = tmp_path / "output"
    outdir.mkdir()
    accepted_base = outdir / "construction" / "initial" / "accepted"
    accepted_log = accepted_base.with_suffix(".log")
    cell = ConvexCell(
        1,
        (
            (0.0, 0.0),
            (plan.domain_side_length, 0.0),
            (plan.domain_side_length, plan.domain_side_length),
            (0.0, plan.domain_side_length),
        ),
    )
    monkeypatch.setattr(
        particle_pipeline,
        "_initial_balanced_stage",
        lambda **kwargs: (
            object(),
            (cell,),
            {
                "stage_id": 0,
                "lambda": 0.0,
                "decision": "accept",
                "admissible": True,
                "metrics": {"admissible": True},
            },
            accepted_base,
            accepted_log,
        ),
    )
    rejected = {
        "admissible": False,
        "failure_reason": "synthetic_rejection",
        "invalid_cell_ids": [],
        "impossible_particle_ids": [],
    }
    monkeypatch.setattr(
        particle_pipeline,
        "_run_capacity_feedback_attempt",
        lambda **kwargs: (None, None, dict(rejected)),
    )
    monkeypatch.setattr(
        particle_pipeline,
        "_run_continuation_attempt",
        lambda **kwargs: (None, None, dict(rejected)),
    )

    with pytest.raises(PipelineError, match="ultimo lambda admisible"):
        particle_pipeline._generate_containers_continuation(
            neper=Path("/fake/neper"),
            outdir=outdir,
            plan=plan,
            attempts=1,
            max_relative_difference=0.05,
            initial_step=0.10,
            minimum_step=0.06,
            balanced_maximum_scale=0.95,
            maximum_iterations=10,
            resume_path=None,
        )

    report_text = (outdir / "container_continuation_report.json").read_text(
        encoding="utf-8"
    )
    report = json.loads(report_text)
    assert report["status"] == "blocked"
    assert report["last_admissible_lambda"] == pytest.approx(0.0)
    assert report["next_delta_lambda"] == pytest.approx(0.05)
    assert report["stages"][-1]["decision"] == "revert"
    assert "NaN" not in report_text and "Infinity" not in report_text


def test_particle_matrix_none_writes_geometry_and_reports_without_gmsh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    gradation = _gradation(tmp_path / "gradation.csv")
    outdir = tmp_path / "output"
    args = build_parser().parse_args(
        [
            "--model",
            "particle-matrix",
            "--spatial-dimension",
            "2",
            "--particle-count",
            "1",
            "--particle-fraction",
            "0.5",
            "--gradation-file",
            str(gradation),
            "--mesher",
            "none",
            "--mesh-size",
            "-2",
            "--outdir",
            str(outdir),
        ]
    )
    executable_requests = []

    def fake_find(name: str) -> Path:
        executable_requests.append(name)
        if name == "gmsh":
            raise AssertionError("--mesher none no debe buscar Gmsh")
        return Path("/fake/neper")

    def fake_containers(*, outdir: Path, plan, **kwargs):
        side = plan.domain_side_length
        for suffix in ("tess", "geo", "stcell"):
            (outdir / f"container_tessellation.{suffix}").write_text(
                "synthetic\n", encoding="utf-8"
            )
        report = {
            "admissible": True,
            "cell_count": 1,
            "maximum_container_relative_difference": 0.0,
        }
        (outdir / "container_report.json").write_text(
            json.dumps(report), encoding="utf-8"
        )
        return (
            None,
            (ConvexCell(1, ((0.0, 0.0), (side, 0.0), (side, side), (0.0, side))),),
            report,
        )

    monkeypatch.setattr(particle_pipeline, "find_executable", fake_find)
    monkeypatch.setattr(particle_pipeline, "tool_version", lambda executable: "fake")
    monkeypatch.setattr(particle_pipeline, "_generate_containers", fake_containers)

    summary = particle_pipeline.run_particle_matrix_pipeline(args)

    assert summary["valid"]
    assert executable_requests == ["neper"]
    assert summary["mesh"] is None
    assert summary["derived_configuration"]["mesh_size"] is None
    assert (outdir / "particle_matrix.geo").is_file()
    assert (outdir / "particle_geometry_report.json").is_file()
    assert (outdir / "physical_groups.json").is_file()
    assert not list(outdir.glob("mesh_gmsh.*"))


RUN_INTEGRATION = os.environ.get("RUN_PARTICLE_INTEGRATION_TESTS") == "1"


@pytest.mark.integration
@pytest.mark.skipif(
    not RUN_INTEGRATION,
    reason="usar RUN_PARTICLE_INTEGRATION_TESTS=1 para ejecutar Neper/Gmsh",
)
@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("mesher", ["none", "gmsh"])
def test_real_small_particle_matrix_pipeline(
    tmp_path: Path, dimension: int, mesher: str
):
    gradation = _gradation(tmp_path / "gradation.csv")
    arguments = [
        "--model",
        "particle-matrix",
        "--spatial-dimension",
        str(dimension),
        "--particle-count",
        "2",
        "--particle-fraction",
        "0.5",
        "--gradation-file",
        str(gradation),
        "--container-attempts",
        "1",
        "--mesher",
        mesher,
        "--outdir",
        str(tmp_path / "output"),
    ]
    if mesher == "gmsh":
        arguments.extend(("--mesh-size", "0.04"))
    summary = neper_delaunay.run_pipeline(build_parser().parse_args(arguments))
    assert summary["valid"]
    assert summary["phase_geometry"]["particle_count"] == 2
    assert summary["phase_geometry"]["matrix_region_count"] == 1
    assert summary["phase_geometry"]["particle_fraction"] == pytest.approx(0.5)
    if mesher == "gmsh":
        assert summary["mesh"]["valid"]
        assert summary["mesh"]["components"]["particles"] == 2


@pytest.mark.integration
@pytest.mark.skipif(
    not RUN_INTEGRATION,
    reason="usar RUN_PARTICLE_INTEGRATION_TESTS=1 para probar reanudacion",
)
def test_real_continuation_can_resume_a_completed_search(tmp_path: Path):
    gradation = _gradation(tmp_path / "gradation.csv")
    first_output = tmp_path / "first"
    common = [
        "--model",
        "particle-matrix",
        "--spatial-dimension",
        "2",
        "--particle-count",
        "2",
        "--particle-fraction",
        "0.5",
        "--gradation-file",
        str(gradation),
        "--container-attempts",
        "1",
        "--container-strategy",
        "continuation",
        "--mesher",
        "none",
    ]
    first = neper_delaunay.run_pipeline(
        build_parser().parse_args([*common, "--outdir", str(first_output)])
    )
    resumed_output = tmp_path / "resumed"
    resumed = neper_delaunay.run_pipeline(
        build_parser().parse_args(
            [
                *common,
                "--resume-container-search",
                str(first_output),
                "--outdir",
                str(resumed_output),
            ]
        )
    )
    continuation = json.loads(
        (resumed_output / "container_continuation_report.json").read_text(
            encoding="utf-8"
        )
    )
    original_continuation = json.loads(
        (first_output / "container_continuation_report.json").read_text(
            encoding="utf-8"
        )
    )

    assert first["valid"] and resumed["valid"]
    assert continuation["status"] == "complete"
    assert continuation["lambda_final"] == pytest.approx(1.0)
    assert continuation["resume_count"] == 1
    assert continuation["stages"][-1]["decision"] == "accept"
    assert [stage["lambda"] for stage in continuation["stages"]] == [
        stage["lambda"] for stage in original_continuation["stages"]
    ]


RUN_SCALING = os.environ.get("RUN_PARTICLE_SCALING_TESTS") == "1"
RUN_CONTINUATION = os.environ.get("RUN_PARTICLE_CONTINUATION_TESTS") == "1"


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(
    not RUN_SCALING,
    reason="usar RUN_PARTICLE_SCALING_TESTS=1 para las puertas de escalamiento",
)
@pytest.mark.parametrize(
    (
        "dimension",
        "particle_count",
        "gradation_tolerance",
        "gradation_file",
        "mesh_size",
        "quality_threshold",
    ),
    [
        (2, 50, 0.01, "examples/gradation_case_001.csv", 0.03, 0.02),
        (3, 10, 0.30, "examples/gradation_case_001.csv", 0.03, 0.02),
        (3, 50, 0.01, "examples/gradation_uniform_smoke.csv", 0.05, 0.01),
    ],
)
def test_real_particle_matrix_scaling_gate(
    tmp_path: Path,
    dimension: int,
    particle_count: int,
    gradation_tolerance: float,
    gradation_file: str,
    mesh_size: float,
    quality_threshold: float,
):
    args = build_parser().parse_args(
        [
            "--model",
            "particle-matrix",
            "--spatial-dimension",
            str(dimension),
            "--particle-count",
            str(particle_count),
            "--particle-fraction",
            "0.5",
            "--gradation-file",
            gradation_file,
            "--gradation-tolerance",
            str(gradation_tolerance),
            "--container-attempts",
            "1",
            "--mesher",
            "gmsh",
            "--mesh-size",
            str(mesh_size),
            "--quality-threshold",
            str(quality_threshold),
            "--outdir",
            str(tmp_path / "output"),
        ]
    )
    summary = neper_delaunay.run_pipeline(args)
    assert summary["valid"]
    assert summary["mesh"]["components"]["particles"] == particle_count


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(
    not RUN_CONTINUATION,
    reason="usar RUN_PARTICLE_CONTINUATION_TESTS=1 para N=50/100/250",
)
@pytest.mark.parametrize(
    ("particle_count", "gradation_tolerance", "gradation_file", "container_tolerance"),
    [
        (50, 0.01, "examples/gradation_uniform_smoke.csv", 0.05),
        (100, 0.06, "examples/gradation_case_001.csv", 0.05),
        (250, 0.02, "examples/gradation_case_001.csv", 0.05),
    ],
)
def test_real_progressive_continuation_gate(
    tmp_path: Path,
    particle_count: int,
    gradation_tolerance: float,
    gradation_file: str,
    container_tolerance: float,
):
    outdir = tmp_path / "output"
    args = build_parser().parse_args(
        [
            "--model",
            "particle-matrix",
            "--spatial-dimension",
            "3",
            "--particle-count",
            str(particle_count),
            "--particle-fraction",
            "0.5",
            "--gradation-file",
            gradation_file,
            "--gradation-tolerance",
            str(gradation_tolerance),
            "--seed",
            "20260824",
            "--container-strategy",
            "continuation",
            "--max-volume-difference",
            str(container_tolerance),
            "--mesher",
            "none",
            "--outdir",
            str(outdir),
        ]
    )
    summary = neper_delaunay.run_pipeline(args)
    continuation = json.loads(
        (outdir / "container_continuation_report.json").read_text(encoding="utf-8")
    )
    containers = summary["container_tessellation"]

    assert summary["valid"]
    assert continuation["lambda_final"] == pytest.approx(1.0)
    assert containers["cell_count"] == particle_count
    assert containers["invalid_cell_ids"] == []
    assert containers["impossible_particle_ids"] == []
    assert 0.0 < containers["minimum_scale_factor"]
    assert containers["maximum_scale_factor"] < 1.0
    assert (
        containers["maximum_container_relative_difference"]
        <= container_tolerance + 1.0e-12
    )
    assert containers["domain_relative_error"] <= 1.0e-8
    assert containers["stcell_cross_check"]["valid"]
    assert summary["phase_geometry"]["valid"]
    assert summary["phase_geometry"]["particle_count"] == particle_count
    assert summary["mesh"] is None


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("RUN_PARTICLE_1000_TEST") != "1",
    reason="usar RUN_PARTICLE_1000_TEST=1 para el caso 3D de 1000 sin malla",
)
def test_real_reference_1000_particle_geometry_without_mesh(tmp_path: Path):
    args = build_parser().parse_args(
        [
            "--model",
            "particle-matrix",
            "--spatial-dimension",
            "3",
            "--particle-count",
            "1000",
            "--particle-fraction",
            "0.5",
            "--gradation-file",
            "examples/gradation_case_001.csv",
            "--gradation-tolerance",
            "0.01",
            "--seed",
            "20260824",
            "--container-attempts",
            "4",
            "--container-strategy",
            "continuation",
            "--continuation-initial-step",
            "0.10",
            "--continuation-min-step",
            "0.00625",
            "--balanced-maximum-scale",
            "0.95",
            "--container-stage-maxiter",
            "10000",
            "--max-volume-difference",
            "0.05",
            "--mesher",
            "none",
            "--outdir",
            str(tmp_path / "output"),
        ]
    )
    summary = neper_delaunay.run_pipeline(args)
    continuation = json.loads(
        (tmp_path / "output" / "container_continuation_report.json").read_text(
            encoding="utf-8"
        )
    )
    containers = summary["container_tessellation"]

    assert summary["valid"]
    assert continuation["status"] == "complete"
    assert continuation["lambda_final"] == pytest.approx(1.0)
    assert containers["admissible"]
    assert containers["cell_count"] == 1000
    assert containers["invalid_cell_ids"] == []
    assert containers["impossible_particle_ids"] == []
    assert 0.0 < containers["minimum_scale_factor"]
    assert containers["maximum_scale_factor"] < 1.0
    assert containers["maximum_container_relative_difference"] <= 0.05
    assert containers["domain_relative_error"] <= 1.0e-8
    assert containers["stcell_cross_check"]["valid"]
    assert summary["phase_geometry"]["valid"]
    assert summary["phase_geometry"]["particle_count"] == 1000
    assert summary["mesh"] is None
