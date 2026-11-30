import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

import cellular_automata.neighbourhoods  # noqa: F401  (registers the neighbourhoods)
from cellular_automata.Geometry import Geometry
from cellular_automata.Neighbourhood import Neighbourhood
from cellular_automata.neighbourhoods.MooreNeighbourhood import MooreNeighbourhood
from cellular_automata.registry import NEIGHBOURHOODS, register_tracker
from cellular_automata.State import State


@register_tracker
class StateTracker:
    """Records the chosen keys of a run, every `record_every` steps.

    The first and last step are always recorded; `steps` lists the step number of
    each recorded frame. Lookups (`frame`, `to_state`, `to_renderer_frame`) take a
    simulation step number, not a frame index; -1 means the last recorded frame.
    """

    def __init__(self, keys: list[str], record_every: int = 1) -> None:
        if isinstance(record_every, bool) or not isinstance(record_every, int) or record_every < 1:
            raise ValueError(f"record_every must be a positive integer, got {record_every!r}")
        self.record_every = record_every
        self.history: dict[str, list[np.ndarray]] = {key: [] for key in keys}
        self.steps: list[int] = []
        self.geometry: Geometry | None = None
        self.key_layers: dict[str, int] = {}
        # set by CellularAutomaton so saved runs record the seed that produced them
        self.seed: int | None = None

    @staticmethod
    def _default_axes(ndim: int) -> str:
        axis_names = "xyzabcdefghijklmnopqrstuvw"
        if ndim > len(axis_names):
            raise ValueError(f"cannot infer axes for {ndim} dimensions")
        return axis_names[:ndim]

    @staticmethod
    def _normalize_file_path(filename: str) -> Path:
        file_path = Path(filename)

        if file_path.suffix == ".npz":
            return file_path

        base_dir = Path("output_files/tracked_simulations")
        if file_path.is_absolute() or len(file_path.parts) > 1:
            return file_path.with_suffix(".npz")

        return base_dir / f"{file_path.name}.npz"

    @staticmethod
    def _infer_spatial_shape(frames: list[np.ndarray]) -> tuple[int, ...]:
        if not frames:
            raise ValueError("cannot infer geometry from an empty tracker")

        spatial_shape = list(frames[0].shape)
        for frame in frames[1:]:
            candidate_shape = frame.shape
            prefix_length = 0
            for left_dim, right_dim in zip(spatial_shape, candidate_shape, strict=False):
                if left_dim != right_dim:
                    break
                prefix_length += 1
            spatial_shape = spatial_shape[:prefix_length]

        if not spatial_shape:
            raise ValueError("tracked arrays do not share a common spatial shape")

        return tuple(spatial_shape)

    @staticmethod
    def _neighbourhood_name(geometry: Geometry) -> str | None:
        """The registry name of the geometry's neighbourhood class, or None if unregistered."""
        neighbourhood_class = type(geometry.neighbourhood)
        for name in NEIGHBOURHOODS.names():
            if NEIGHBOURHOODS.get(name) is neighbourhood_class:
                return name
        return None

    @staticmethod
    def _load_neighbourhood(metadata: dict) -> Neighbourhood:
        """Rebuild the saved neighbourhood; Moore if it can't be.

        Files saved before the neighbourhood was recorded have no entry and were
        Moore. A neighbourhood that wasn't registered when saved (None) or isn't
        registered now also gives Moore, with a warning, so the file still loads.
        """
        if "geometry_neighbourhood" not in metadata:
            return MooreNeighbourhood()
        name = metadata["geometry_neighbourhood"]
        if name is None or name not in NEIGHBOURHOODS.names():
            reason = "was not registered" if name is None else f"'{name}' is not registered"
            warnings.warn(
                f"the saved neighbourhood {reason}; the geometry uses MooreNeighbourhood",
                stacklevel=3,
            )
            return MooreNeighbourhood()
        return NEIGHBOURHOODS.get(name)()

    def record_step(self, state: State, step_no: int, final: bool = False) -> None:
        """Record `state` if `step_no` is a multiple of `record_every`, or if `final`.

        A step that is already recorded is not recorded twice.
        """
        if self.steps and self.steps[-1] == step_no:
            return
        if step_no % self.record_every != 0 and not final:
            return
        if self.geometry is None:
            self.geometry = state.geometry

        self.steps.append(step_no)
        for key in self.history:
            self.history[key].append(state[key].copy())
            self.key_layers[key] = state.key_layers[state.key_to_index[key]]

    def save(self, filename: str = "tracked_simulation") -> None:
        """Save the history. Paths resolve like `load()`: a bare name goes to
        output_files/tracked_simulations/<name>.npz, anything else is used as given."""
        if filename == "tracked_simulation":
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{filename}_{timestamp}"
        file_path = self._normalize_file_path(filename)

        stacked_history = {key: np.stack(arrays, axis=0) for key, arrays in self.history.items()}

        metadata = {
            "geometry_size": list(self.geometry.size) if self.geometry else None,
            "geometry_axes": self.geometry.axes if self.geometry else None,
            "geometry_periodicity": self.geometry.periodicity if self.geometry else "",
            "geometry_neighbourhood": (
                self._neighbourhood_name(self.geometry) if self.geometry else None
            ),
            "keys": list(self.history.keys()),
            "key_layers": [self.key_layers.get(key, 1) for key in self.history],
            "seed": self.seed,
            "steps": self.steps,
            "record_every": self.record_every,
        }

        file_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            file_path,
            __state_tracker_metadata__=np.array(json.dumps(metadata)),
            **stacked_history,  # type: ignore[arg-type]  # numpy's stubs reject **arrays
        )

    def get_history(self) -> dict[str, list[np.ndarray]]:
        return self.history

    @classmethod
    def load(cls, filename: str) -> "StateTracker":
        """Load a file written by `save()`; `filename` resolves the same way.

        There is no default name: `save()` with no name adds a timestamp, so the
        file it wrote can't be guessed.
        """
        file_path = cls._normalize_file_path(filename)

        with np.load(file_path) as loaded:
            metadata = None
            if "__state_tracker_metadata__" in loaded.files:
                metadata = json.loads(str(loaded["__state_tracker_metadata__"].item()))

            history = {
                key: [frame.copy() for frame in loaded[key]]
                for key in loaded.files
                if key != "__state_tracker_metadata__"
            }

        tracker = cls(list(history.keys()), record_every=(metadata or {}).get("record_every", 1))
        tracker.history = history
        frames = len(next(iter(history.values()), []))
        # files saved before record_every recorded every step
        tracker.steps = list((metadata or {}).get("steps") or range(frames))
        if metadata:
            tracker.seed = metadata.get("seed")

        if metadata and metadata.get("geometry_size"):
            tracker.geometry = Geometry(
                size=tuple(metadata["geometry_size"]),
                axes=metadata.get("geometry_axes")
                or cls._default_axes(len(metadata["geometry_size"])),
                periodicity=metadata.get("geometry_periodicity", ""),
                # files saved before the neighbourhood was recorded used Moore
                neighbourhood=cls._load_neighbourhood(metadata),
            )

            tracker.key_layers = {
                key: int(layer_count)
                for key, layer_count in zip(
                    metadata.get("keys", []), metadata.get("key_layers", []), strict=False
                )
            }

        return tracker

    def frame_index(self, step_no: int = -1) -> int:
        """Position in the history of the frame recorded at simulation step `step_no`.

        -1 means the last recorded frame. Raises ValueError if the step wasn't recorded
        (with `record_every > 1` most steps aren't).
        """
        if not self.steps:
            raise ValueError("the tracker has no recorded frames")
        if step_no == -1:
            return len(self.steps) - 1
        try:
            return self.steps.index(step_no)
        except ValueError:
            raise ValueError(
                f"step {step_no} was not recorded; the recorded steps are {self.steps}"
            ) from None

    def frame(self, step_no: int = -1) -> dict[str, np.ndarray]:
        """The tracked arrays recorded at simulation step `step_no` (-1: the last)."""
        index = self.frame_index(step_no)
        return {key: values[index].copy() for key, values in self.history.items()}

    def to_state(
        self,
        step_no: int = -1,
        geometry: Geometry | None = None,
        axes: str | None = None,
        periodicity: str = "",
    ) -> State:
        frame = self.frame(step_no)

        if geometry is None:
            if self.geometry is not None:
                geometry = self.geometry
            else:
                spatial_shape = self._infer_spatial_shape(list(frame.values()))
                geometry = Geometry(
                    size=spatial_shape,
                    axes=axes or self._default_axes(len(spatial_shape)),
                    periodicity=periodicity,
                )
        elif self.geometry is not None and geometry.size != self.geometry.size:
            raise ValueError("provided geometry does not match the tracked spatial shape")

        key_layers = []
        key_dtypes: dict[str, np.dtype | type] = {}
        spatial_rank = len(geometry.size)
        for key, values in frame.items():
            tracked_layers = self.key_layers.get(key)

            if tracked_layers is not None:
                key_layers.append(tracked_layers)
            elif values.ndim == spatial_rank:
                key_layers.append(1)
            elif values.ndim == spatial_rank + 1:
                key_layers.append(values.shape[-1])
            else:
                raise ValueError(f"tracked key '{key}' has unsupported shape {values.shape}")
            key_dtypes[key] = values.dtype

        state = State(
            geometry=geometry,
            cell_keys=list(frame.keys()),
            key_layers=key_layers,
            key_dtypes=key_dtypes,
            random=False,
        )

        for key, values in frame.items():
            state[key] = values

        return state

    def to_renderer_frame(self, step_no: int = -1) -> np.ndarray:
        frame = self.frame(step_no)

        if len(frame) == 1:
            return next(iter(frame.values())).copy()

        rendered_keys = []
        if self.geometry is not None:
            spatial_rank = len(self.geometry.size)
        else:
            spatial_rank = len(self._infer_spatial_shape(list(frame.values())))

        for values in frame.values():
            if values.ndim == spatial_rank + 1:
                rendered_keys.append(values.max(axis=-1))
            else:
                rendered_keys.append(values)

        return np.stack(rendered_keys, axis=0)


class TrackedStatePlayback:
    """Steps through a tracker's recorded frames, e.g. for a replay.

    `step_no` is the simulation step to start at (it must have been recorded; -1 is
    the last frame) and is updated to the step currently shown. `stride` counts
    recorded frames, not simulation steps: each call advances `stride` frames, so
    `stride=1` shows every recorded frame whatever `record_every` was. Playback stops
    on the last frame.
    """

    def __init__(
        self,
        tracker: StateTracker,
        step_no: int = 0,
        geometry: Geometry | None = None,
        axes: str | None = None,
        periodicity: str = "",
        stride: int = 1,
    ) -> None:
        if stride < 1:
            raise ValueError(f"stride must be at least 1, got {stride}")
        self.tracker = tracker
        self._frame_index = tracker.frame_index(step_no)
        self.step_no = tracker.steps[self._frame_index]
        self.geometry = geometry
        self.axes = axes
        self.periodicity = periodicity
        self.state = tracker.to_state(self.step_no, geometry, axes, periodicity)
        self.stride = stride

    def __call__(self, step: bool = True) -> np.ndarray:
        if step:
            self._frame_index = min(self._frame_index + self.stride, len(self.tracker.steps) - 1)
            self.step_no = self.tracker.steps[self._frame_index]

        self.state = self.tracker.to_state(self.step_no, self.geometry, self.axes, self.periodicity)
        return self.tracker.to_renderer_frame(self.step_no)
