import argparse
from pathlib import Path

from models import SUPPORTED_MODELS, normalize_model_name
from test import GradCAMConfig, TestConfig, evaluate_checkpoint, generate_gradcam_for_checkpoint
from train import TrainConfig, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train supported models for chest X-ray pneumonia classification."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("chest_xray"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(SUPPORTED_MODELS),
        type=normalize_model_name,
        choices=SUPPORTED_MODELS,
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--contrast-alpha", type=float, default=0.1)
    parser.add_argument("--contrast-temperature", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.set_defaults(amp=True)
    parser.add_argument(
        "--grad-cam-only",
        action="store_true",
        help="Skip training/testing and generate Grad-CAM heatmaps from existing checkpoints.",
    )
    parser.add_argument(
        "--generate-grad-cam",
        action="store_true",
        help="Generate Grad-CAM heatmaps after each model is trained and tested.",
    )
    parser.add_argument("--grad-cam-alpha", type=float, default=0.45)
    parser.add_argument(
        "--grad-cam-splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=["train", "val", "test"],
    )

    pretrained = parser.add_mutually_exclusive_group()
    pretrained.add_argument("--pretrained", dest="pretrained", action="store_true")
    pretrained.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    parser.set_defaults(pretrained=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    for model_name in args.models:
        model_name = normalize_model_name(model_name)
        checkpoint_path = Path(args.output_dir) / model_name / "best_model.pt"

        if args.grad_cam_only:
            run_gradcam(args, model_name, checkpoint_path)
            continue

        train_config = TrainConfig(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            model_name=model_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            image_size=args.image_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            contrast_alpha=args.contrast_alpha,
            contrast_temperature=args.contrast_temperature,
            patience=args.patience,
            min_delta=args.min_delta,
            num_workers=args.num_workers,
            pretrained=args.pretrained,
            freeze_backbone=args.freeze_backbone,
            amp=args.amp,
            seed=args.seed,
            device=args.device,
        )
        checkpoint_path = train_model(train_config)

        test_config = TestConfig(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            model_name=model_name,
            checkpoint_path=checkpoint_path,
            batch_size=args.batch_size,
            image_size=args.image_size,
            num_workers=args.num_workers,
            threshold=args.threshold,
            device=args.device,
        )
        evaluate_checkpoint(test_config)

        if args.generate_grad_cam:
            run_gradcam(args, model_name, checkpoint_path)


def run_gradcam(args: argparse.Namespace, model_name: str, checkpoint_path: Path) -> None:
    gradcam_config = GradCAMConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=model_name,
        checkpoint_path=checkpoint_path,
        image_size=args.image_size,
        splits=tuple(args.grad_cam_splits),
        threshold=args.threshold,
        alpha=args.grad_cam_alpha,
        device=args.device,
    )
    generate_gradcam_for_checkpoint(gradcam_config)


if __name__ == "__main__":
    main()
