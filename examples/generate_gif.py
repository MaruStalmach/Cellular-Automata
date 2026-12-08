###############################
# Example usage
# python examples/generate_gif.py -h
# python examples/generate_gif.py -f multispecies_experiment -k bact_red bact_green bact_blue --fps 12
# python examples/generate_gif.py -f demo -k alive --duration 8
##############################################################

import argparse
from collections.abc import Sequence
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from numpy.typing import ArrayLike

from cellular_automata.tracking.playback import frame_for_keys, parse_keys
from cellular_automata.tracking.StateTracker import StateTracker, TrackedStatePlayback


def frame_duration_ms(n_frames: int, fps: float, duration: float | None) -> float:
    """Per-frame GIF duration in milliseconds, which imageio's GIF writer expects.

    `duration` is the total GIF length in seconds and overrides `fps` when set.
    """
    if duration is not None:
        return 1000.0 * duration / n_frames
    return 1000.0 / fps


def write_gif(output_path: Path, frames: Sequence[ArrayLike], frame_ms: float, loop: int) -> None:
    imageio.mimsave(output_path, list(frames), duration=frame_ms, loop=loop)


def main() -> None:
    from cellular_automata.rendering.Renderer import CARenderer

    parser = argparse.ArgumentParser(
        prog="generate_gif",
        description="Replay a tracked simulation in the renderer",
    )
    parser.add_argument("-f", "--file", required=True, help="tracked .npz file name")
    parser.add_argument(
        "-k",
        "--keys",
        nargs="+",
        help="one or more keys to render, separated by spaces or commas",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="GIF frame rate when duration is not set",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="total GIF duration in seconds; overrides fps when set",
    )
    parser.add_argument(
        "--loop",
        type=int,
        default=0,
        help="GIF loop count; 0 means loop forever",
    )
    parser.add_argument(
        "-s", "--stride", default=1, help="recorded frames to advance per replay step"
    )

    args = parser.parse_args()

    tracker = StateTracker.load(args.file)
    selected_keys = parse_keys(args.keys, tracker.history.keys())
    stride = int(args.stride)

    if not selected_keys:
        raise ValueError("no keys selected for replay")

    # start on the second recorded frame (the first if there is only one)
    first_step = tracker.steps[min(1, len(tracker.steps) - 1)]
    playback = TrackedStatePlayback(tracker, step_no=first_step, stride=stride)
    spatial_rank = len(playback.state.geometry.size)
    captured_frames: list[np.ndarray] = []
    should_capture_frame = False

    def update_callback(step: bool = True):
        nonlocal should_capture_frame
        if step:
            should_capture_frame = True
            playback(step=True)
        return frame_for_keys(playback.state, selected_keys, spatial_rank)

    def frame_callback(frame: np.ndarray) -> None:
        nonlocal should_capture_frame
        if should_capture_frame:
            captured_frames.append(frame)
            should_capture_frame = False

    def save_gif() -> None:
        if not captured_frames:
            print("No frames captured yet; press P to record frames before saving a GIF.")
            return

        output_dir = Path("output_files/gifs")
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{Path(args.file).stem}.gif"

        frame_ms = frame_duration_ms(len(captured_frames), fps=args.fps, duration=args.duration)
        write_gif(output_path, captured_frames, frame_ms, loop=args.loop)
        print(f"Saved GIF to {output_path}")

    first_frame = frame_for_keys(playback.state, selected_keys, spatial_rank)

    renderer = CARenderer(
        init_state=first_frame,
        width=1200,
        height=800,
        update_callback=update_callback,
        frame_callback=frame_callback,
        gif_callback=save_gif,
        keys_to_render=len(selected_keys),
    )
    renderer.run()


if __name__ == "__main__":
    main()
