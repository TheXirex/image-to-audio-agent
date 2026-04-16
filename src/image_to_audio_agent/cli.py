import argparse
from pathlib import Path

from PIL import Image

from image_to_audio_agent.pipeline import ImageToAudioAgent


def main() -> None:
	parser = argparse.ArgumentParser(description="Run image-to-audio pipeline")
	parser.add_argument("--image", required=True, help="Path to input image")
	parser.add_argument("--duration", type=float, default=8.0, help="Audio duration in seconds")
	parser.add_argument("--steps", type=int, default=250, help="Stable Audio inference steps")
	parser.add_argument("--guidance-scale", type=float, default=5.0, help="Stable Audio guidance scale")
	parser.add_argument("--seed", type=int, default=0, help="Random seed")
	parser.add_argument("--negative", default=None, help="Negative prompt (optional)")
	parser.add_argument("--output-dir", default="outputs", help="Directory for output wav")
	args = parser.parse_args()

	image = Image.open(args.image).convert("RGB")
	agent = ImageToAudioAgent()
	result = agent.run(
		image=image,
		output_dir=Path(args.output_dir),
		negative_prompt=args.negative,
		duration_s=args.duration,
		num_inference_steps=args.steps,
		guidance_scale=args.guidance_scale,
		seed=args.seed,
	)

	print("Caption:")
	print(result.caption)
	print("\nAudio prompt:")
	print(result.audio_prompt)
	print(f"\nSaved audio: {result.audio_path}")


if __name__ == "__main__":
	main()
