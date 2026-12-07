"""Run the installed GateProp-VAD command from a source checkout."""

from gateprop_vad.cli.train import _build_flat_features, _load_feature_file, _prepare_eval_ground_truth, main


if __name__ == "__main__":
    main()
