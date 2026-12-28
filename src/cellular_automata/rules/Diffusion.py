import numpy as np

from cellular_automata.Geometry import Geometry
from cellular_automata.registry import register_rule
from cellular_automata.Rule import Rule, StepContext, require_3d
from cellular_automata.State import State


@register_rule
class Diffusion(Rule):
    """Random walk diffusion based on "Quantitative Cellular Automaton Model For Biofilms" by Pizarro G.

    arguments:
    a - defined as p0/p3, where p0 is probability that a particle wont change direction and p3 is probability that a particle will make a 180 deg turn
    p - probability for a particle to do a 90 deg turn. p=p1=p2=p4=p5 because of symmetry.
    restore_threshold - how many lost particles are put back at once (default 100)
    restore_face - where they are put back: an axis and a side, e.g. "z+" (default) is the
        highest z-layer that has empty slots, "z-" the lowest

    Boundaries (decision D4, #87):
    - non-periodic edges reflect: a particle about to leave the grid turns 180 degrees
      instead, so no particle leaves through an edge
    - when particles collide in one slot, all but one are deleted and counted as lost;
      once `restore_threshold` are lost, that many are placed at random in empty slots
      of the `restore_face` layer (fewer if it has fewer empty slots; the rest wait),
      so collisions conserve mass on average
    """

    def __init__(
        self,
        geometry: Geometry,
        time_step: float,
        a: float,
        p: float,
        target_key: str = "substrate",
        biofilm_key: str | None = None,
        biofilm_disruption: float = 0.8,
        restore_threshold: int = 100,
        restore_face: str = "z+",
    ):
        super().__init__(geometry, time_step)
        require_3d(type(self).__name__, geometry)

        if (
            isinstance(restore_threshold, bool)
            or not isinstance(restore_threshold, (int, np.integer))
            or restore_threshold < 1
        ):
            raise ValueError(
                f"Diffusion: restore_threshold must be a whole number >= 1, "
                f"got {restore_threshold!r}"
            )
        if not (
            isinstance(restore_face, str)
            and len(restore_face) == 2
            and restore_face[0] in geometry.axes
            and restore_face[1] in "+-"
        ):
            raise ValueError(
                f"Diffusion: restore_face {restore_face!r} must be an axis of "
                f"{geometry.axes!r} followed by '+' (high side) or '-' (low side), e.g. 'z+'"
            )
        self.restore_threshold = int(restore_threshold)
        self.restore_axis = geometry.axes.index(restore_face[0])
        self.restore_high = restore_face[1] == "+"

        self.target_key = target_key
        self.biofilm_key = biofilm_key
        self.required_keys.append(target_key)
        if biofilm_key is not None:
            self.required_keys.append(biofilm_key)
        self.p = self._direction_probabilities(a, p, "")
        if self.biofilm_key is not None:
            # calculate new a for when diffusion is in biofilm
            ap = self._calc_a_prim(a, p, biofilm_disruption)
            self.p_bio = self._direction_probabilities(
                ap, p, f" in biofilm (a'={ap} from biofilm_disruption={biofilm_disruption})"
            )
        # preallocated per-slot buffers, reused every call; values are 0..6, so uint8
        self.rolls = np.zeros(shape=geometry.size + (6,), dtype=np.uint8)
        self.layers = np.zeros(shape=geometry.size + (6,), dtype=np.uint8)
        self.shift_buffer = np.zeros(shape=geometry.size, dtype=np.uint8)
        self._slot_index = np.arange(6, dtype=np.uint8)
        self.lost_particles: int = 0

    @staticmethod
    def _direction_probabilities(a: float, p: float, where: str) -> list[float]:
        """[p0, p1, p2, p3, p4, p5] for `a` = p0/p3 and 90-degree turns `p`.

        Raises ValueError unless every entry is >= 0 and they sum to 1, which needs
        p <= 0.25 and a >= 0 (rng.choice would otherwise fail on the first step).
        """
        if a == -1:
            raise ValueError(f"Diffusion: a must not be -1{where} (p3 = (1 - 4p) / (a + 1))")
        p3 = (1 - 4 * p) / (a + 1)
        probabilities = [a * p3, p, p, p3, p, p]
        # p3 * (a + 1) + 4p == 1 by construction (and NaN already fails >= 0), so the
        # sum check is only a guard against future changes to this formula
        if not (all(value >= 0 for value in probabilities) and np.isclose(sum(probabilities), 1)):
            raise ValueError(
                f"Diffusion: direction probabilities{where} {probabilities} must all be >= 0 "
                f"and sum to 1 (needs 0 <= p <= 0.25 and a >= 0; got a={a}, p={p})"
            )
        return probabilities

    @staticmethod
    def _calc_a_prim(x, p, d):
        a = 12 * p
        b = -12 * p + 6
        e = -1 / 2 / p + 2
        f = (1 - 2 * p) / 12 / p
        g = f + e / (a * x + b)
        xp = e / a / (d * g - f) - b / a
        return xp

    def apply_state(self, state, ctx: StepContext | None = None) -> State:

        source = state[self.target_key]

        if self.biofilm_key is not None:
            biofilm_source = state[self.biofilm_key]

        # each layer corresponds to the dircetion a particle is moving, list p contains probablities of the next direction
        # p0 - no change, p3 - 180 deg turn, p1,p2,p4,p5 - 90 degree turns

        # layer 0 - +z
        # l1      - +y
        # l2      - +x
        # l3      - -z
        # l4      - -y
        # l5      - -x
        self.rolls.fill(0)
        if self.biofilm_key is not None:
            particle_mask = source == 1
            # a cell is biofilm when any layer of the biofilm key is 1
            bio_mask = self._cell_mask(biofilm_source == 1)
            # broadcast over the 6 direction slots
            bio_mask = bio_mask[..., None]
            particle_in_bio = particle_mask & bio_mask
            particle_out_bio = particle_mask & (~bio_mask)
            pib_amt = particle_in_bio.sum()
            pob_amt = particle_out_bio.sum()
            self.rolls[particle_out_bio] = self.rng.choice(
                [0, 1, 2, 3, 4, 5], size=(pob_amt,), p=self.p
            ).astype(np.uint8)
            self.rolls[particle_in_bio] = self.rng.choice(
                [0, 1, 2, 3, 4, 5], size=(pib_amt,), p=self.p_bio
            ).astype(np.uint8)
        else:
            roll_amt = source[source == 1].sum()
            self.rolls[source == 1] = self.rng.choice(
                [0, 1, 2, 3, 4, 5], size=(roll_amt,), p=self.p
            ).astype(np.uint8)

        # in place: a new array here would defeat the preallocated buffer
        np.add(self.rolls, self._slot_index, out=self.rolls)
        np.remainder(self.rolls, 6, out=self.rolls)
        # set empty cells as invalid value
        np.copyto(self.rolls, 6, where=(source == 0))

        # change direction 180 deg for particles that would collide with wall
        for ax in (2, 1, 0):
            if ax not in state.geometry.periodic_dims:
                forward_layer = -1 * ax + 2  # moving towards +ax
                backward_layer = (forward_layer + 3) % 6  # moving towards -ax
                sel: list[slice | int] = [slice(None)] * 4
                sel[ax] = -1
                self.rolls[tuple(sel)][self.rolls[tuple(sel)] == forward_layer] = backward_layer
                sel[ax] = 0
                self.rolls[tuple(sel)][self.rolls[tuple(sel)] == backward_layer] = forward_layer

        # reset layers to zeros
        self.layers[...] = 0

        # does check for collisions
        for i in range(6):
            self.layers[..., i] = np.count_nonzero(self.rolls == i, axis=-1)

        # doesnt check for collisions, some particles disappear
        # for i in range(6):
        #     self.layers[np.any(self.rolls==i,axis=-1),i]=1

        # move particles according to their movement direction (corresponding layer)
        # layer 0 - +z
        # l1      - +y
        # l2      - +x
        # l3      - -z
        # l4      - -y
        # l5      - -x

        def shift_roll(layer: np.ndarray, axis: int, shift: int, periodic=False) -> None:
            buffer = self.shift_buffer
            buffer[...] = layer
            layer.fill(0)

            source_slices: list[slice | int] = [slice(None)] * layer.ndim
            target_slices: list[slice | int] = [slice(None)] * layer.ndim
            edge_target: list[slice | int] = [slice(None)] * layer.ndim
            edge_source: list[slice | int] = [slice(None)] * layer.ndim
            if shift > 0:
                source_slices[axis] = slice(None, -shift)
                target_slices[axis] = slice(shift, None)
                if periodic:
                    edge_source[axis] = -1
                    edge_target[axis] = 0
            else:
                source_slices[axis] = slice(-shift, None)
                target_slices[axis] = slice(None, shift)
                if periodic:
                    edge_source[axis] = 0
                    edge_target[axis] = -1

            layer[tuple(target_slices)] = buffer[tuple(source_slices)]
            if periodic:
                layer[tuple(edge_target)] = buffer[tuple(edge_source)]

        for i, ax_dir in enumerate([(2, 1), (1, 1), (0, 1)]):
            ax, dir = ax_dir
            if ax in state.geometry.periodic_dims:
                shift_roll(self.layers[..., i], ax, dir, periodic=True)
                shift_roll(self.layers[..., i + 3], ax, -dir, periodic=True)
            else:
                shift_roll(self.layers[..., i], ax, dir)
                shift_roll(self.layers[..., i + 3], ax, -dir)

        collided = self.layers[self.layers > 1]
        self.lost_particles += int(collided.sum(dtype=np.int64)) - collided.size
        # naive collision resolution -> delete colliding particles
        # (the boundary model is an open question: D4 in docs/code-quality-plan.md)
        self.layers[self.layers > 1] = 1
        # put lost particles back in batches of restore_threshold
        if self.lost_particles >= self.restore_threshold:
            self._restore_random()

        state[self.target_key] = self.layers[...]
        return state

    def _restore_random(self):
        """Place up to restore_threshold lost particles in the restore_face layer.

        That is the highest (or, for a "-" face, lowest) layer along the restore axis
        that has empty slots. Only as many as there are empty slots are placed; the
        rest stay counted in `lost_particles` and are placed in a later step.
        """
        empty = np.nonzero(self.layers == 0)  # x, y, z, slot
        if empty[0].size == 0:
            return
        along = empty[self.restore_axis]
        layer = along.max() if self.restore_high else along.min()
        in_layer = along == layer
        empty = tuple(coords[in_layer] for coords in empty)
        count = min(self.restore_threshold, empty[0].shape[0])
        selection = self.rng.choice(a=empty[0].shape[0], size=(count,), replace=False)
        self.layers[tuple(coords[selection] for coords in empty)] = 1
        self.lost_particles -= count
