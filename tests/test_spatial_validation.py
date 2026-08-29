from types import SimpleNamespace

import numpy as np

from external_postprocess.spatial_validation import validate_spatial_distribution


def test_spatial_validation_rejects_size_sorted_particle_cloud():
    particles = []
    particle_id = 0
    for x in np.linspace(2.0, 98.0, 8):
        for y in np.linspace(5.0, 195.0, 4):
            for z in np.linspace(2.0, 98.0, 4):
                particle_id += 1
                particles.append(
                    SimpleNamespace(
                        center=np.asarray((x, y, z)),
                        measure=1.0 + x**3,
                    )
                )

    report = validate_spatial_distribution(particles, (100.0, 200.0, 100.0))

    assert not report["valid"]
    assert not report["checks"]["size_axis_spearman"]
    assert report["maximum_absolute_size_axis_spearman"] > 0.9


def test_small_synthetic_cloud_skips_statistics():
    particles = [
        SimpleNamespace(center=np.asarray((float(index), 1.0, 1.0)), measure=1.0)
        for index in range(4)
    ]

    report = validate_spatial_distribution(particles, (10.0, 10.0, 10.0))

    assert report["valid"]
    assert not report["statistically_applicable"]
