"""Shader compile and link failures raise ShaderError (ARCH-3).

OpenGL is replaced by a fake module, so this runs without a GPU or the render extra.
"""

import importlib
import sys
import types
from pathlib import Path

import pytest

SHADER_MODULE = "cellular_automata.rendering.Shader"


class FakeGL(types.ModuleType):
    """Just enough of OpenGL.GL for Shader, with switchable failures."""

    GL_COMPILE_STATUS, GL_LINK_STATUS, GL_FALSE, GL_TRUE = 1, 2, 0, 1
    GL_VERTEX_SHADER, GL_FRAGMENT_SHADER = 10, 11

    def __init__(self):
        super().__init__("OpenGL.GL")
        self.failing_stage = None
        self.link_fails = False
        self.log = b"0:3: syntax error"
        self.deleted = []
        self.deleted_programs = []
        self.attached = []
        self._stages = {}

    def glCreateProgram(self):
        return 100

    def glCreateShader(self, stage):
        handle = len(self._stages) + 1
        self._stages[handle] = stage
        return handle

    def glShaderSource(self, shader, source):
        pass

    def glCompileShader(self, shader):
        pass

    def glGetShaderiv(self, shader, name):
        failed = self._stages[shader] == self.failing_stage
        return self.GL_FALSE if failed else self.GL_TRUE

    def glGetShaderInfoLog(self, shader):
        return self.log  # PyOpenGL gives bytes, or "" (a str) for an empty log

    def glAttachShader(self, program, shader):
        self.attached.append(shader)

    def glDeleteShader(self, shader):
        self.deleted.append(shader)

    def glDeleteProgram(self, program):
        self.deleted_programs.append(program)

    def glLinkProgram(self, program):
        pass

    def glGetProgramiv(self, program, name):
        return self.GL_FALSE if self.link_fails else self.GL_TRUE

    def glGetProgramInfoLog(self, program):
        return b"undefined varying"

    def glUseProgram(self, program):
        pass


RENDERING_MODULES = ("Renderer", "Camera", "Shader")


@pytest.fixture
def fresh_rendering_modules():
    """Let a test import the rendering modules against fakes, then put back what was there.

    monkeypatch can't do this: with raising=False it records nothing for a module
    that wasn't imported yet, so the fake-backed one would stay behind.
    """
    import cellular_automata.rendering as rendering

    full = {name: f"cellular_automata.rendering.{name}" for name in RENDERING_MODULES}
    saved_modules = {name: sys.modules.pop(full[name], None) for name in RENDERING_MODULES}
    saved_attrs = {name: vars(rendering).pop(name, None) for name in RENDERING_MODULES}
    yield
    for name in RENDERING_MODULES:
        sys.modules.pop(full[name], None)
        vars(rendering).pop(name, None)
        if saved_modules[name] is not None:
            sys.modules[full[name]] = saved_modules[name]
        if saved_attrs[name] is not None:
            setattr(rendering, name, saved_attrs[name])


@pytest.fixture
def gl(monkeypatch, fresh_rendering_modules):
    fake = FakeGL()
    opengl = types.ModuleType("OpenGL")
    opengl.GL = fake
    monkeypatch.setitem(sys.modules, "OpenGL", opengl)
    monkeypatch.setitem(sys.modules, "OpenGL.GL", fake)
    return fake


@pytest.fixture
def shader_module(gl):
    return importlib.import_module(SHADER_MODULE)


@pytest.fixture
def source(tmp_path: Path) -> str:
    path = tmp_path / "shader.glsl"
    path.write_text("void main() {}")
    return str(path)


def test_working_shaders_compile_attach_and_link(gl, shader_module, source):
    shader = shader_module.Shader()

    shader.add_vertex(source)
    shader.add_fragment(source)
    shader.link_program()

    assert gl.attached == [1, 2]


@pytest.mark.parametrize(
    "stage, add, label",
    [
        (FakeGL.GL_VERTEX_SHADER, "add_vertex", "Vertex"),
        (FakeGL.GL_FRAGMENT_SHADER, "add_fragment", "Fragment"),
    ],
)
def test_compile_failure_raises_with_stage_file_and_log(
    gl, shader_module, source, stage, add, label
):
    # the fragment error used to be printed as "Vertex Shader Error" and ignored
    gl.failing_stage = stage
    shader = shader_module.Shader()

    with pytest.raises(shader_module.ShaderError) as raised:
        getattr(shader, add)(source)

    message = str(raised.value)
    assert message.startswith(f"{label} shader {source} failed to compile")
    assert "0:3: syntax error" in message
    assert gl.attached == []
    assert gl.deleted == [1]


def test_link_failure_raises_with_log(gl, shader_module, source):
    gl.link_fails = True
    shader = shader_module.Shader()
    shader.add_vertex(source)

    with pytest.raises(shader_module.ShaderError, match="failed to link:\nundefined varying"):
        shader.link_program()
    assert gl.deleted_programs == [100]


def test_empty_compile_log_still_raises(gl, shader_module, source):
    gl.failing_stage = FakeGL.GL_VERTEX_SHADER
    gl.log = ""

    with pytest.raises(shader_module.ShaderError, match=f"Vertex shader {source} failed"):
        shader_module.Shader().add_vertex(source)


def test_unreadable_file_raises_shader_error(gl, shader_module, tmp_path):
    missing = tmp_path / "missing.frag"

    with pytest.raises(shader_module.ShaderError, match="Fragment shader .* could not be read"):
        shader_module.Shader().add_fragment(str(missing))


def test_build_shader_uses_the_packaged_shader_files(gl, shader_module):
    shader = shader_module.build_shader("solid.vert", "solid.frag")

    assert gl.attached == [1, 2]
    assert isinstance(shader, shader_module.Shader)


def test_shader_error_is_a_runtime_error(shader_module):
    assert issubclass(shader_module.ShaderError, RuntimeError)


def test_renderer_terminates_glfw_when_a_shader_fails(monkeypatch, fresh_rendering_modules):
    """A shader failure must not leave GLFW initialised (fake glfw, glm and OpenGL)."""
    from unittest import mock

    import numpy as np

    for name in ["glfw", "glm", "OpenGL", "OpenGL.GL"]:
        monkeypatch.setitem(sys.modules, name, mock.MagicMock(name=name))
    renderer = importlib.import_module("cellular_automata.rendering.Renderer")
    shader = sys.modules[SHADER_MODULE]

    def fail(vertex, fragment):
        raise shader.ShaderError("Vertex shader solid.vert failed to compile:\nbroken")

    monkeypatch.setattr(renderer, "build_shader", fail)

    with pytest.raises(shader.ShaderError, match="broken"):
        renderer.CARenderer(np.zeros((2, 2, 2)), 64, 64)

    sys.modules["glfw"].terminate.assert_called_once_with()


@pytest.fixture
def mocked_renderer(monkeypatch, fresh_rendering_modules):
    """The renderer module imported against mocked glfw, glm and OpenGL."""
    from unittest import mock

    for name in ["glfw", "glm", "OpenGL", "OpenGL.GL"]:
        monkeypatch.setitem(sys.modules, name, mock.MagicMock(name=name))
    return importlib.import_module("cellular_automata.rendering.Renderer")


def test_incomplete_framebuffer_raises_and_terminates_glfw(mocked_renderer, monkeypatch):
    monkeypatch.setattr(mocked_renderer, "glCheckFramebufferStatus", lambda target: 0x8CD6)
    monkeypatch.setattr(mocked_renderer, "GL_FRAMEBUFFER_COMPLETE", 0x8CD5)

    with pytest.raises(RuntimeError, match="opaque framebuffer is incomplete"):
        mocked_renderer.CARenderer._check_framebuffer("opaque")

    mocked_renderer.glfw.terminate.assert_called_once_with()


def test_complete_framebuffer_passes(mocked_renderer, monkeypatch):
    monkeypatch.setattr(mocked_renderer, "glCheckFramebufferStatus", lambda target: 0x8CD5)
    monkeypatch.setattr(mocked_renderer, "GL_FRAMEBUFFER_COMPLETE", 0x8CD5)

    mocked_renderer.CARenderer._check_framebuffer("opaque")

    mocked_renderer.glfw.terminate.assert_not_called()


# --- state uploads and cross-sections (PERF-2) ---------------------------------------


@pytest.fixture
def built_renderer(mocked_renderer, monkeypatch):
    """A CARenderer for a 4x5x6 grid built against mocks.

    Returns (renderer, uploads, module); `uploads` lists ("alloc" | "update", array) for
    every shader-storage upload, in order.
    """
    from unittest import mock

    import numpy as np

    uploads = []
    storage = mocked_renderer.GL_SHADER_STORAGE_BUFFER

    def buffer_data(target, size, data, usage):
        if target is storage:
            uploads.append(("alloc", np.array(data)))

    def buffer_sub_data(target, offset, size, data):
        assert target is storage and offset == 0 and size == data.nbytes
        uploads.append(("update", data))

    monkeypatch.setattr(mocked_renderer, "build_shader", lambda vertex, fragment: mock.MagicMock())
    monkeypatch.setattr(mocked_renderer, "glCheckFramebufferStatus", lambda target: 1)
    monkeypatch.setattr(mocked_renderer, "GL_FRAMEBUFFER_COMPLETE", 1)
    monkeypatch.setattr(mocked_renderer, "glBufferData", buffer_data)
    monkeypatch.setattr(mocked_renderer, "glBufferSubData", buffer_sub_data)
    monkeypatch.setattr(mocked_renderer, "glUniform3f", mock.MagicMock(name="glUniform3f"))
    state = np.arange(4 * 5 * 6, dtype=np.uint8).reshape(4, 5, 6)
    renderer = mocked_renderer.CARenderer(state, 64, 64)
    return renderer, uploads, mocked_renderer


def test_stepping_reuses_the_buffer_and_uploads_contiguous_float32(built_renderer):
    import numpy as np

    renderer, uploads, _ = built_renderer
    assert [kind for kind, _ in uploads] == ["alloc"]  # allocated once when built
    new_state = np.ones((4, 5, 6))

    renderer.set_ca_state(new_state)

    kind, data = uploads[-1]
    assert kind == "update"
    assert data.dtype == np.float32 and data.flags.c_contiguous
    np.testing.assert_array_equal(data, new_state)


def test_a_state_of_a_new_size_reallocates_the_buffer(built_renderer):
    import numpy as np

    renderer, uploads, _ = built_renderer

    renderer.set_ca_state(np.ones((2, 4, 5, 6)))

    kind, data = uploads[-1]
    assert kind == "alloc" and data.shape == (2, 4, 5, 6)


@pytest.mark.parametrize(
    "axis, grid, cells", [(0, (1, 5, 6), 30), (1, (4, 1, 6), 24), (2, (4, 5, 1), 20)]
)
def test_cross_section_shows_one_layer_along_each_axis(built_renderer, axis, grid, cells):
    import numpy as np

    renderer, uploads, module = built_renderer
    renderer.cs_axis = axis
    renderer.layer = 2

    renderer._toggle_cross_section()

    sel = [slice(None)] * 3
    sel[axis] = 2
    np.testing.assert_array_equal(uploads[-1][1], renderer.ca_state[tuple(sel)])
    assert module.glUniform3f.call_args.args[1:] == grid
    assert renderer.num_cells == cells


def test_switching_the_cut_axis_updates_the_grid_size(built_renderer):
    renderer, _, module = built_renderer
    renderer._toggle_cross_section()

    renderer.cs_axis = 2
    renderer._update_cs()

    assert module.glUniform3f.call_args.args[1:] == (4, 5, 1)


def test_stepping_in_cross_section_mode_uploads_the_layer_not_the_grid(built_renderer):
    import numpy as np

    renderer, uploads, _ = built_renderer
    renderer.layer = 1
    renderer._toggle_cross_section()
    new_state = np.random.default_rng(0).random((4, 5, 6))

    renderer.set_ca_state(new_state)

    np.testing.assert_array_equal(uploads[-1][1], new_state[1].astype(np.float32))
    assert renderer.num_cells == 30


def test_leaving_cross_section_mode_shows_the_whole_grid(built_renderer):
    renderer, uploads, module = built_renderer
    renderer._toggle_cross_section()

    renderer._toggle_cross_section()

    assert uploads[-1][1].shape == (4, 5, 6)
    assert module.glUniform3f.call_args.args[1:] == (4, 5, 6)
    assert renderer.num_cells == 120


def test_cross_section_layer_is_clamped_to_the_cut_axis(built_renderer):
    renderer, _, _ = built_renderer
    renderer.cs_axis = 0  # length 4, while the last axis has length 6
    renderer.layer = 5

    renderer._toggle_cross_section()

    assert renderer.layer == 3


@pytest.fixture
def uniforms(built_renderer, monkeypatch):
    """Records the last value set for each (program, uniform name) pair from now on."""
    _, _, module = built_renderer
    values = {}
    monkeypatch.setattr(module, "glGetUniformLocation", lambda program, name: (program, name))
    for setter in ("glUniform1f", "glUniform1i", "glUniform3f"):
        monkeypatch.setattr(
            module, setter, lambda location, *value: values.__setitem__(location, value)
        )
    return values


def _build(module, state, **kwargs):
    return module.CARenderer(state, 64, 64, **kwargs)


@pytest.mark.parametrize(
    "shape, keys, grid", [((4, 5, 6), 1, (4, 5, 6)), ((2, 4, 5, 6), 2, (4, 5, 6))]
)
def test_construction_sets_the_whole_grid_uniforms(built_renderer, uniforms, shape, keys, grid):
    import numpy as np

    _, uploads, module = built_renderer
    del uploads[:]

    renderer = _build(module, np.ones(shape), keys_to_render=keys)

    trans = renderer.transShader.program
    assert uniforms[(trans, "grid_size")] == grid
    assert uniforms[(trans, "Ualpha")] == (0.2,)
    assert uniforms[(trans, "n_keys")] == (keys,)
    assert uniforms[(trans, "window_width")] == (64,)
    assert uniforms[(trans, "window_height")] == (64,)
    assert [(kind, data.shape) for kind, data in uploads] == [("alloc", shape)]
    assert renderer.num_cells == 120


# --- keys work without an update_callback (HYG-7) -------------------------------------


def _press_and_run_one_frame(renderer, module, monkeypatch, *keys):
    """Press `keys`, then run one iteration of the main loop (render stubbed out)."""
    from unittest import mock

    for key in keys:
        renderer._key_callback(renderer.window, key, 0, module.glfw.PRESS, 0)
    monkeypatch.setattr(
        module.glfw, "window_should_close", mock.MagicMock(side_effect=[False, True])
    )
    monkeypatch.setattr(renderer, "render", mock.MagicMock())
    renderer.run()
    renderer.render.assert_called_once_with()


def test_cross_section_keys_work_without_an_update_callback(built_renderer, monkeypatch):
    renderer, _, module = built_renderer
    assert renderer.update_callback is None
    glfw = module.glfw

    _press_and_run_one_frame(renderer, module, monkeypatch, glfw.KEY_C)
    assert renderer.cross_section and renderer.num_cells == 30

    _press_and_run_one_frame(renderer, module, monkeypatch, glfw.KEY_L, glfw.KEY_L)
    assert renderer.layer == 1  # one press per key per frame, as before

    _press_and_run_one_frame(renderer, module, monkeypatch, glfw.KEY_X)
    assert renderer.cs_axis == 1 and renderer.num_cells == 24

    _press_and_run_one_frame(renderer, module, monkeypatch, glfw.KEY_J)
    assert renderer.layer == 0


def test_step_key_without_an_update_callback_does_nothing(built_renderer, monkeypatch):
    renderer, uploads, module = built_renderer
    before = len(uploads)

    _press_and_run_one_frame(renderer, module, monkeypatch, module.glfw.KEY_P)

    assert len(uploads) == before
    assert not renderer.p_press


def test_step_key_with_an_update_callback_shows_the_new_state(built_renderer, monkeypatch):
    import numpy as np

    renderer, uploads, module = built_renderer
    new_state = np.full((4, 5, 6), 3.0)
    renderer.update_callback = lambda: new_state

    _press_and_run_one_frame(renderer, module, monkeypatch, module.glfw.KEY_P)

    np.testing.assert_array_equal(uploads[-1][1], new_state)


def test_gif_key_without_an_update_callback_calls_the_gif_callback(built_renderer, monkeypatch):
    from unittest import mock

    renderer, _, module = built_renderer
    renderer.gif_callback = mock.MagicMock()

    _press_and_run_one_frame(renderer, module, monkeypatch, module.glfw.KEY_G)

    renderer.gif_callback.assert_called_once_with()


def test_no_fake_backed_rendering_module_is_left_behind():
    """Runs after the faked tests in this file; they must have restored sys.modules."""
    import cellular_automata.rendering as rendering

    for name in RENDERING_MODULES:
        for module in (
            sys.modules.get(f"cellular_automata.rendering.{name}"),
            vars(rendering).get(name),
        ):
            if module is None:
                continue
            for dependency in ("glCreateProgram", "glfw", "glm"):
                value = getattr(module, dependency, None)
                assert not isinstance(getattr(value, "__self__", None), FakeGL)
                assert type(value).__module__ != "unittest.mock"
