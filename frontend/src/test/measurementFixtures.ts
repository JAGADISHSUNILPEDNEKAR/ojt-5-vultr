/**
 * Measurement and evaluation fixtures captured from the real backend.
 *
 * Produced by `MeasurementService` and `MetricsService` on a concentric
 * synthetic lesion (enhancing core r≤5.5 mm, necrotic shell to r≤9 mm, edema
 * to r≤14 mm) at 1 mm isotropic spacing, scored against a ground truth whose
 * enhancing sphere is grown to r≤6.2 mm. Every number below is service
 * output, not a hand-written plausible value, so a drift in either service's
 * contract shows up here as a test failure.
 *
 * The evaluation numbers carry the point of the nested regions: NCR Dice is
 * 0.936 and ET Dice 0.840 because the enhancing boundary moved, yet TC Dice
 * is exactly 1.0 — the voxels moved *within* the tumour core, which the
 * per-label view cannot show.
 */

import type { EvaluationInfo, Measurements } from "../types/api";

export const realMeasurements: Measurements = {
  synthetic: false,
  description: null,
  voxel_spacing_mm: [
    1.0,
    1.0,
    1.0
  ],
  voxel_volume_mm3: 1.0,
  foreground_voxels: 11513,
  foreground_volume_mm3: 11513.0,
  foreground_volume_cm3: 11.513,
  regions: [
    {
      region: "NCR (Necrotic Core)",
      label: 1,
      voxel_count: 2332,
      volume_mm3: 2332.0,
      volume_cm3: 2.332,
      present: true,
      bounding_box: {
        min: [
          39,
          35,
          21
        ],
        max: [
          57,
          53,
          39
        ]
      },
      centroid_voxel_mm_offset: [
        48.0,
        44.0,
        30.0
      ],
      centroid_scanner_mm: [
        72.0,
        52.0,
        -10.0
      ],
      extent: {
        max_3d_mm: 18.0,
        major_axis_mm: 16.1245154965971,
        minor_axis_mm: 16.1245154965971,
        bidimensional_product_mm2: 259.99999999999994,
        reference_slice_index: 26,
        reference_slice_axis: 2
      }
    },
    {
      region: "ED (Peritumoral Edema)",
      label: 2,
      voxel_count: 8442,
      volume_mm3: 8442.0,
      volume_cm3: 8.442,
      present: true,
      bounding_box: {
        min: [
          34,
          30,
          16
        ],
        max: [
          62,
          58,
          44
        ]
      },
      centroid_voxel_mm_offset: [
        48.0,
        44.0,
        30.0
      ],
      centroid_scanner_mm: [
        72.0,
        52.0,
        -10.0
      ],
      extent: {
        max_3d_mm: 28.0,
        major_axis_mm: 26.076809620810597,
        minor_axis_mm: 26.076809620810593,
        bidimensional_product_mm2: 680.0,
        reference_slice_index: 25,
        reference_slice_axis: 2
      }
    },
    {
      region: "ET (Enhancing Tumor)",
      label: 4,
      voxel_count: 739,
      volume_mm3: 739.0,
      volume_cm3: 0.739,
      present: true,
      bounding_box: {
        min: [
          43,
          39,
          25
        ],
        max: [
          53,
          49,
          35
        ]
      },
      centroid_voxel_mm_offset: [
        48.0,
        44.0,
        30.0
      ],
      centroid_scanner_mm: [
        72.0,
        52.0,
        -10.0
      ],
      extent: {
        max_3d_mm: 10.954451150103322,
        major_axis_mm: 10.770329614269007,
        minor_axis_mm: 10.77032961426901,
        bidimensional_product_mm2: 116.0,
        reference_slice_index: 29,
        reference_slice_axis: 2
      }
    }
  ],
  composites: [
    {
      key: "WT",
      region: "WT (Whole Tumor)",
      labels: [
        1,
        2,
        4
      ],
      voxel_count: 11513,
      volume_mm3: 11513.0,
      volume_cm3: 11.513,
      present: true,
      bounding_box: {
        min: [
          34,
          30,
          16
        ],
        max: [
          62,
          58,
          44
        ]
      },
      centroid_voxel_mm_offset: [
        48.0,
        44.0,
        30.0
      ],
      centroid_scanner_mm: [
        72.0,
        52.0,
        -10.0
      ],
      extent: {
        max_3d_mm: 28.0,
        major_axis_mm: 28.0,
        minor_axis_mm: 28.0,
        bidimensional_product_mm2: 784.0,
        reference_slice_index: 30,
        reference_slice_axis: 2
      }
    },
    {
      key: "TC",
      region: "TC (Tumor Core)",
      labels: [
        1,
        4
      ],
      voxel_count: 3071,
      volume_mm3: 3071.0,
      volume_cm3: 3.071,
      present: true,
      bounding_box: {
        min: [
          39,
          35,
          21
        ],
        max: [
          57,
          53,
          39
        ]
      },
      centroid_voxel_mm_offset: [
        48.0,
        44.0,
        30.0
      ],
      centroid_scanner_mm: [
        72.0,
        52.0,
        -10.0
      ],
      extent: {
        max_3d_mm: 18.0,
        major_axis_mm: 18.0,
        minor_axis_mm: 18.0,
        bidimensional_product_mm2: 324.0,
        reference_slice_index: 30,
        reference_slice_axis: 2
      }
    },
    {
      key: "ET",
      region: "ET (Enhancing Tumor)",
      labels: [
        4
      ],
      voxel_count: 739,
      volume_mm3: 739.0,
      volume_cm3: 0.739,
      present: true,
      bounding_box: {
        min: [
          43,
          39,
          25
        ],
        max: [
          53,
          49,
          35
        ]
      },
      centroid_voxel_mm_offset: [
        48.0,
        44.0,
        30.0
      ],
      centroid_scanner_mm: [
        72.0,
        52.0,
        -10.0
      ],
      extent: {
        max_3d_mm: 10.954451150103322,
        major_axis_mm: 10.770329614269007,
        minor_axis_mm: 10.77032961426901,
        bidimensional_product_mm2: 116.0,
        reference_slice_index: 29,
        reference_slice_axis: 2
      }
    }
  ],
  derived: {
    enhancing_tumor_present: true,
    necrotic_fraction_of_core: 0.7593617714099641,
    edema_to_core_ratio: 2.7489417127971345
  }
};

export const realEvaluation: EvaluationInfo = {
  available: true,
  ground_truth_available: true,
  per_class: [
    {
      class_name: "NCR (Necrotic Core)",
      label: 1,
      dice: {
        value: 0.9356458238247376,
        both_empty: false
      },
      hd95: {
        value_mm: 1.0,
        defined: true,
        reason: null
      }
    },
    {
      class_name: "ED (Peritumoral Edema)",
      label: 2,
      dice: {
        value: 1.0,
        both_empty: false
      },
      hd95: {
        value_mm: 0.0,
        defined: true,
        reason: null
      }
    },
    {
      class_name: "ET (Enhancing Tumor)",
      label: 4,
      dice: {
        value: 0.8397727272727272,
        both_empty: false
      },
      hd95: {
        value_mm: 1.0,
        defined: true,
        reason: null
      }
    }
  ],
  mean_dice: {
    value: 0.9251395170324882,
    both_empty: false
  },
  mean_hd95: {
    value_mm: 0.6666666666666666,
    defined: true,
    reason: null
  },
  per_composite: [
    {
      key: "WT",
      class_name: "WT (Whole Tumor)",
      labels: [
        1,
        2,
        4
      ],
      dice: {
        value: 1.0,
        both_empty: false
      },
      hd95: {
        value_mm: 0.0,
        defined: true,
        reason: null
      }
    },
    {
      key: "TC",
      class_name: "TC (Tumor Core)",
      labels: [
        1,
        4
      ],
      dice: {
        value: 1.0,
        both_empty: false
      },
      hd95: {
        value_mm: 0.0,
        defined: true,
        reason: null
      }
    },
    {
      key: "ET",
      class_name: "ET (Enhancing Tumor)",
      labels: [
        4
      ],
      dice: {
        value: 0.8397727272727272,
        both_empty: false
      },
      hd95: {
        value_mm: 1.0,
        defined: true,
        reason: null
      }
    }
  ],
  mean_composite_dice: {
    value: 0.9465909090909091,
    both_empty: false
  },
  mean_composite_hd95: {
    value_mm: 0.3333333333333333,
    defined: true,
    reason: null
  }
};
