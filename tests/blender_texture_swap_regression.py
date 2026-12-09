"""Exercise the Texture Swap node through Blender's normal Generate Mod action."""

import json
import re
import sys
import tempfile
from pathlib import Path

import bmesh
import bpy

TESTS = Path(__file__).resolve().parent
if "LoyalTools" not in sys.modules:
    sys.path.insert(0, str(TESTS.parents[1]))
sys.path.insert(0, str(TESTS))

import zzmi_synthetic_dump


def add_png(folder, filename, value):
    image = bpy.data.images.new(filename, 32, 32, alpha=True)
    image.pixels[:] = [value, 1.0 - value, 0.25, 1.0] * (32 * 32)
    image.filepath_raw = str(folder / filename)
    image.file_format = 'PNG'
    image.save()
    bpy.data.images.remove(image)


def parse_ini(text):
    sections = {}
    for line in text.splitlines():
        if line.startswith("[") and line.endswith("]"):
            lines = sections.setdefault(line[1:-1], [])
        elif sections:
            lines.append(line.strip())
    return sections


def _drawn_textures(sections, section, settings, destinations, *, restore):
    """Check the emitted conditions and the resource state at each draw."""
    native = {"diffuse": "native_diffuse", "light": "native_light", "material": "native_material"}
    slots = native.copy()
    snapshot = {}
    matched_filters = set()
    resources = {
        name: line.removeprefix("filename = Textures/")
        for name, lines in sections.items() for line in lines if line.startswith("filename = Textures/")
    }
    seen = []
    drivers = {r"run = CommandList\ZZMI\SetTextures", r"run = CommandList\RabbitFx\SetTextures",
               r"run = CommandList\EFMITTL\SetTextures"}

    def execute(lines):
        active = [True]
        matched = []
        mesh = ""
        for line in lines:
            match = re.fullmatch(r"(if|elif) (\$[\w]+) == (\d+)", line)
            if match:
                is_match = settings[match[2]] == int(match[3])
                if match[1] == "if":
                    active.append(active[-1] and is_match)
                    matched.append(is_match)
                else:
                    active[-1] = active[-2] and not matched[-1] and is_match
                    matched[-1] |= is_match
            elif line == "else":
                active[-1] = active[-2] and not matched[-1]
            elif line == "endif":
                active.pop()
                matched.pop()
            elif active[-1]:
                if line == "run = SnapshotInitialTextures":
                    snapshot.update(slots)
                elif line == "run = RestoreInitialTextures":
                    slots.update(snapshot)
                    matched_filters.clear()
                elif line in drivers:
                    for dest, role in destinations.items():
                        if dest.startswith("Resource\\") and (texture := resources.pop(dest, None)):
                            slots[role] = texture
                elif " = " in line:
                    left, right = line.split(" = ", 1)
                    texture = resources.get(right.removeprefix("ref "))
                    if left.startswith("Resource"):
                        resources[left] = texture
                    elif left in destinations:
                        if left.startswith("ps-t[Filter"):
                            assert left not in matched_filters, "A filter was reapplied without restoring the snapshot."
                            matched_filters.add(left)
                        slots[destinations[left]] = texture
                elif line.startswith("; [mesh:"):
                    mesh = line.split("]", 1)[0].removeprefix("; [mesh:")
                if line.startswith(("drawindexed =", "drawindexedinstanced =")):
                    seen.append((mesh, slots["diffuse"], slots["light"], slots["material"]))
        assert active == [True], lines

    execute(sections[section])
    if restore:
        assert slots == native, slots
    return seen


def give_test_marks_original_dhash(workspace):
    for path in workspace.rglob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        marks = data.get("TextureMarkUpInfoList", []) if isinstance(data, dict) else []
        for mark in marks:
            number = int(mark["MarkHash"], 16)
            mark["SourceDHash"] = f"{number:016x}"
            mark["SourceFormat"] = "BC7_UNORM_SRGB"
        if marks:
            path.write_text(json.dumps(data), encoding="utf-8")


def check_edit_mode_export(tree, original, second, other, output, root, props, detail):
    from LoyalTools.blueprint.preprocess_cache import PreProcessCache

    def export():
        return bpy.ops.ssmt.generate_mod_blueprint(blueprint_name=tree.name)

    def state():
        return (bpy.context.mode, bpy.context.view_layer.objects.active.name,
                {o.name for o in bpy.context.objects_in_mode}, {o.name for o in bpy.context.selected_objects})

    props.enable_preprocess_cache = True
    PreProcessCache.set_override_cache_dir(str(root / 'preprocess-cache'))
    colors = original.data.color_attributes.new('ExtraPointColor', 'BYTE_COLOR', 'POINT')
    assert len(colors.data) == len(original.data.vertices) != len(original.data.loops)
    buffer = output / 'Meshes' / (original.name.split('-')[0] + '-Texcoord.buf')
    assert export() == {'FINISHED'}
    unedited = buffer.read_bytes()

    bpy.ops.object.select_all(action='DESELECT')
    for obj in (original, second):
        obj.select_set(True)
    bpy.context.view_layer.objects.active = original
    bpy.ops.object.mode_set(mode='EDIT')
    other.select_set(True)  # Selected, but outside this multi-object edit session.
    before = state()
    assert before[0] == 'EDIT_MESH' and before[2] == {original.name, second.name} and other.name in before[3]
    bm = bmesh.from_edit_mesh(original.data)
    layer = bm.loops.layers.uv[original.data.uv_layers[0].name]
    next(iter(bm.faces)).loops[0][layer].uv.x += 0.25
    bmesh.update_edit_mesh(original.data, loop_triangles=False, destructive=False)
    assert len(original.data.uv_layers[0].data) == 0
    assert export() == {'FINISHED'} and state() == before
    edited = buffer.read_bytes()
    assert edited != unedited, 'The cache reused geometry from before the UV edit.'
    assert export() == {'FINISHED'} and state() == before and buffer.read_bytes() == edited

    old_file = detail.options[1].filename
    detail.options[1].filename = 'deliberately-missing.png'
    try:
        assert export() == {'CANCELLED'}
    except RuntimeError as error:
        assert 'deliberately-missing.png' in str(error), error
    finally:
        detail.options[1].filename = old_file
    assert state() == before, 'A failed export left the edit session changed.'
    bpy.ops.object.mode_set(mode='OBJECT')
    props.enable_preprocess_cache = False
    assert export() == {'FINISHED'} and buffer.read_bytes() == edited
    PreProcessCache.clear_override_cache_dir()


def check_translucent_mask_scope(tree, object_nodes, body, light, detail, output, ini_name):
    bpy.context.scene.global_properties.standalone_game_preset = 'ZZMI'
    light.texture_type = 'LightMap'
    inserted = []
    for suffix in ('', '.ordinary', '.light', '.second_detail'):
        src = object_nodes[body + suffix].outputs[0]
        dest = src.links[0].to_socket
        node = tree.nodes.new('SSMTNode_Translucency')
        if suffix == '.second_detail':
            node.use_mask_g = True
            node.mask_texture_path = str(output / 'Textures/light.png')
        else:
            node.use_diffuse_alpha = True
        tree.links.new(node.outputs[0], dest)
        tree.links.new(src, node.inputs[0])
        inserted.append((src, dest, node))

    def export_draws():
        assert bpy.ops.ssmt.generate_mod_blueprint(blueprint_name=tree.name) == {'FINISHED'}
        section = parse_ini((output / ini_name).read_text(encoding='utf-8'))['TextureOverride_' + body.replace('-', '_')]
        spans = [i for i, line in enumerate(section) if '[mesh:' in line] + [len(section)]
        draws = {re.search(r'\[mesh:([^\]]+)\]', section[start])[1]: section[start:end]
                 for start, end in zip(spans, spans[1:])}
        return section[:spans[0]], draws

    head, draws = export_draws()
    binding = r'Resource\TTL\TransparencyTex = ref '
    original = binding + 'Resource-' + body + '-DiffuseMap'

    def mask_refs(suffix):
        return [line for line in draws[body + suffix + '_copy'] if line.startswith(binding)]

    assert 'if $outfit == 0' in head, 'The shared Diffuse still switches at the IB.'
    assert mask_refs('.ordinary') == [original], 'An IB switch must keep the original alpha mask.'
    assert mask_refs('.light') == [original], 'A local Light switch must not opt the mask into the IB switch.'
    assert mask_refs('.second_detail') == [binding + 'Resource-TTLMask-light'], 'A separate mask stays fixed.'
    local = draws[body + '_copy']
    surface = r'Resource\ZZMI\Diffuse = ref '
    start = local.index('if $detail == 1')
    end = local.index('endif', start)
    assert local.count('if $detail == 1') == 1
    assert local[start:end+1] == [
        'if $detail == 1', surface + 'Resource-detail', binding + 'Resource-detail',
        'elif $outfit == 0', surface + 'Resource-' + body + '-DiffuseMap', original,
        'elif $outfit == 1', surface + 'Resource-Shared_blue', original,
        'else', original, 'endif',
    ], local[start:end+1]
    driver = local.index(r'run = CommandList\ZZMI\SetTextures')
    draw = local.index(r'run = CommandList\TTL\Draw')
    assert end < driver < draw < local.index(r'Resource\TTL\TransparencyTex = null')
    assert not any(line.startswith(binding) for line in local[driver:])

    args = dict(tree_name=tree.name, node_name=detail.name)
    assert bpy.ops.ssmt.edit_texture_swap_options(**args, action='ADD_TYPE') == {'FINISHED'}
    normal = detail.extra_types[0]
    assert normal.texture_type == 'NormalMap'
    detail.options[0].filename = 'Shared blue.png'
    normal.options[0].filename = 'detail.png'
    normal.options[1].filename = 'Shared blue.png'
    _, draws = export_draws()
    local = draws[body + '_copy']
    normal_target = r'Resource\ZZMI\NormalMap = ref '
    start = local.index('if $detail == 0')
    end = local.index('endif', start)
    assert local[start:end+1] == [
        'if $detail == 0', surface + 'Resource-Shared_blue', normal_target + 'Resource-detail', binding + 'Resource-Shared_blue',
        'elif $detail == 1', surface + 'Resource-detail', normal_target + 'Resource-Shared_blue', binding + 'Resource-detail',
        'endif',
    ], local[start:end+1]
    assert local.count('if $detail == 0') == 1 and end < local.index(r'run = CommandList\ZZMI\SetTextures')
    assert mask_refs('.second_detail') == [binding + 'Resource-TTLMask-light']
    detail.options[0].filename = ''
    assert bpy.ops.ssmt.edit_texture_swap_options(**args, action='REMOVE_TYPE', group_index=1) == {'FINISHED'}
    for src, dest, node in inserted:
        tree.links.new(src, dest)
        tree.nodes.remove(node)


def check_multi_type_node(tree, shared, detail, body, props, output, ini_name):
    from LoyalTools.blueprint import node_texture_swap as module
    from blender_translucency_node_regression import _recorded_calls

    def edit(node, action, group=0, option=0):
        return bpy.ops.ssmt.edit_texture_swap_options(tree_name=tree.name, node_name=node.name,
                                                      group_index=group, option_index=option, action=action)

    props.standalone_game_preset = 'EFMI'
    scratch = tree.nodes.new(module.NODE_TYPE)
    assert edit(scratch, 'ADD_TYPE') == edit(scratch, 'ADD_TYPE') == {'FINISHED'}
    assert [g.texture_type for g in scratch.type_groups()] == ['DiffuseMap', 'NormalMap', 'LightMap']
    assert edit(scratch, 'ADD_TYPE') == {'CANCELLED'}
    props.standalone_game_preset = 'ZZMI'
    assert edit(scratch, 'ADD_TYPE') == {'FINISHED'} and scratch.type_groups()[-1].texture_type == 'MaterialMap'
    assert edit(scratch, 'ADD_TYPE') == {'CANCELLED'}
    for group in scratch.type_groups():
        assert [item[0] for item in module._texture_type_items(group, bpy.context)] == [group.texture_type]
    scratch.extra_types[0].options[0].filename = 'normal.png'
    assert edit(scratch, 'REMOVE_TYPE', 0) == {'FINISHED'}  # Promote the next type with its own choices.
    assert scratch.texture_type == 'NormalMap' and scratch.options[0].filename == 'normal.png'
    assert edit(scratch, 'REMOVE_TYPE', 1) == {'FINISHED'}
    assert [g.texture_type for g in scratch.type_groups()] == ['NormalMap', 'MaterialMap']
    assert edit(scratch, 'REMOVE_TYPE') == {'FINISHED'} and edit(scratch, 'REMOVE_TYPE') == {'CANCELLED'}
    tree.nodes.remove(scratch)

    assert edit(shared, 'ADD_TYPE') == {'FINISHED'}
    group = shared.extra_types[0]
    group.texture_type = 'LightMap'
    group.options[0].filename = body + '-LightMap.dds'
    args = dict(tree_name=tree.name, node_name=shared.name, group_index=1, option_index=1)
    assert bpy.ops.ssmt.choose_texture_swap_image(**args, directory=str(output / 'Textures'),
                                                  filename='light.png') == {'FINISHED'}
    assert group.options[1].filename == 'light.png' and shared.options[1].filename == 'Shared blue.png'
    assert edit(shared, 'CLEAR', 1, 1) == {'FINISHED'}
    assert not group.options[1].filename and shared.options[1].filename == 'Shared blue.png'
    group.options[1].filename = 'light.png'
    assert edit(shared, 'ADD') == {'FINISHED'} and [len(g.options) for g in shared.type_groups()] == [3, 3]
    assert all(not g.options[2].filename for g in shared.type_groups())
    assert edit(shared, 'REMOVE') == {'FINISHED'} and [len(g.options) for g in shared.type_groups()] == [2, 2]
    calls = _recorded_calls(lambda layout: shared.draw_buttons(bpy.context, layout))
    assert sum(name == 'prop' and args[1:] == ('texture_type',) for name, args, _, _ in calls) == 2
    assert [kw['text'] for name, _, kw, _ in calls if name == 'label' and kw.get('translate') is False] == ['Diffuse', 'Light']
    assert sum(name == 'split' for name, _, _, _ in calls) == 2
    assert sum(name == 'operator' and args[0] == 'ssmt.choose_texture_swap_image' for name, args, _, _ in calls) == 4

    assert edit(detail, 'ADD_TYPE') == {'FINISHED'}
    detail.extra_types[0].texture_type = 'MaterialMap'
    detail.extra_types[0].options[1].filename = 'light.png'

    def export():
        assert bpy.ops.ssmt.generate_mod_blueprint(blueprint_name=tree.name) == {'FINISHED'}
        text = (output / ini_name).read_text(encoding='utf-8')
        section = parse_ini(text)['TextureOverride_' + body.replace('-', '_')]
        return text, section[:next(i for i, line in enumerate(section) if '[mesh:' in line)], section

    text, head, section = export()
    assert text.count('[Keyoutfit]') == text.count('[Keydetail]') == 1
    assert head.count('if $outfit == 0') == head.count('elif $outfit == 1') == 1
    for case, diffuse, lightmap in [('if $outfit == 0', 'Resource-' + body + '-DiffuseMap', 'Resource-' + body + '-LightMap'),
                                    ('elif $outfit == 1', 'Resource-Shared_blue', 'Resource-light')]:
        start = head.index(case) + 1
        assert set(head[start:start+2]) == {r'Resource\ZZMI\Diffuse = ref ' + diffuse, r'Resource\ZZMI\LightMap = ref ' + lightmap}
    for i, line in enumerate(section):
        if line == r'Resource\ZZMI\Diffuse = ref Resource-detail':
            assert section[i-1] == 'if $detail == 1'
            end = next(j for j in range(i+1, len(section)) if section[j].startswith('drawindexed ='))
            assert r'Resource\ZZMI\MaterialMap = ref Resource-light' in section[i+1:end]
            assert section[i:end].count(r'run = CommandList\ZZMI\SetTextures') == 1
    assert section.count(r'Resource\ZZMI\Diffuse = ref Resource-detail') == 2

    # An empty first type does not disable the other groups or generate bindings for itself.
    first = [opt.filename for opt in shared.options]
    for opt in shared.options:
        opt.filename = ''
    _, head, _ = export()
    assert r'Resource\ZZMI\LightMap = ref Resource-light' in head and not any('Resource-Shared_blue' in line for line in head)
    for opt, filename in zip(shared.options, first):
        opt.filename = filename


def main():
    assert bpy.ops.preferences.addon_enable(module="LoyalTools") == {'FINISHED'}
    from LoyalTools.blueprint import node_texture_swap
    from LoyalTools.common.global_config import GlobalConfig
    from LoyalTools.common.logic_name import LogicName
    from LoyalTools.ui.ui_panel_extract import wire_objects_into_blueprint

    with tempfile.TemporaryDirectory(prefix="loyal-texture-swap-") as folder:
        root = Path(folder)
        frame = root / "FrameAnalysis-texture-swap"
        frame.mkdir()
        zzmi_synthetic_dump.build_dump(str(frame))
        workspace = root / "textureswap"
        output = root / "mod"
        props = bpy.context.scene.global_properties
        props.workspace_source_mode = "CUSTOM"
        props.custom_workspace_folder_path = str(workspace)
        props.force_standalone_preset = True
        props.standalone_game_preset = LogicName.ZZMI
        props.use_specific_generate_mod_folder_path = True
        props.generate_mod_folder_path = str(output)
        props.open_mod_folder_after_generate_mod = False
        props.zzz_outline_optimization = False
        props.enable_parallel_preprocess = False
        props.enable_parallel_export_rounds = False
        GlobalConfig.read_from_main_json_ssmt4()
        bpy.context.scene.loyal_extract_props.frame_dump_folder = str(frame)
        assert bpy.ops.loyal.extract_zzmi_whole_frame() == {'FINISHED'}
        give_test_marks_original_dhash(workspace)
        tree = bpy.data.node_groups[props.selected_blueprint_name]
        output.mkdir()
        assert bpy.ops.ssmt.generate_mod_blueprint(blueprint_name=tree.name) == {'FINISHED'}
        textures = output / "Textures"
        assert node_texture_swap.texture_folder() == textures and textures.is_dir()
        for number, filename in enumerate(("Shared blue.png", "detail.png", "light.png"), 1):
            add_png(textures, filename, number / 4)
        assert "Shared blue.png" in {path.name for path in node_texture_swap._texture_files(textures)}
        node_texture_swap._preview(textures / "Shared blue.png")
        preview = node_texture_swap._previews[str(textures / "Shared blue.png")]
        assert preview.image_size[0] > 0, "The file must be decodable as a Blender thumbnail."

        body_ib = zzmi_synthetic_dump.BODY["ib"]
        body = body_ib + "-96-0"
        original = bpy.data.objects[body]
        extra = []
        for suffix in (".ordinary", ".light", ".second_detail"):
            obj = original.copy()
            obj.data = original.data.copy()
            obj.name = body + suffix
            bpy.context.scene.collection.objects.link(obj)
            extra.append((body, obj))
        assert wire_objects_into_blueprint(bpy.context, extra, {}) == tree.name
        group = next(node for node in tree.nodes if node.bl_idname == 'SSMTNode_Object_Group')
        object_nodes = {node.object_name: node for node in tree.nodes if node.bl_idname == 'SSMTNode_Object_Info'}

        def attach(node):
            tree.links.new(node.outputs[0], next(socket for socket in group.inputs if not socket.is_linked))

        def swap(variable, role):
            node = tree.nodes.new(node_texture_swap.NODE_TYPE)
            node.custom_var_name = variable
            node.texture_type = role
            return node

        shared = swap("outfit", "DiffuseMap")
        assert shared.bl_rna.properties["texture_type"].name == "tex type"
        shared.ib_hash = body_ib
        attach(shared)
        choices = node_texture_swap._search_project_ibs(shared, bpy.context, "")
        assert body_ib in choices and zzmi_synthetic_dump.FACE["ib"] in choices, choices
        assert [item[1] for item in node_texture_swap._texture_type_items(shared, bpy.context)] == [
            "Diffuse", "Normal", "Light", "Material",
        ]
        view = bpy.context.preferences.view
        view.language = 'zh_HANS'
        view.use_translate_interface = True
        translations = bpy.app.translations
        context = shared.bl_rna.properties["texture_type"].translation_context
        assert translations.pgettext_iface("Diffuse") == "漫射"
        assert [translations.pgettext_iface(label, context) for label in ("Diffuse", "Normal", "Light", "Material")] == [
            "Diffuse", "Normal", "Light", "Material",
        ]
        args = dict(tree_name=tree.name, node_name=shared.name)
        assert all(not option.filename for option in shared.options)
        assert bpy.ops.ssmt.edit_texture_swap_options(**args, action='ADD') == {'FINISHED'}
        assert len(shared.options) == 3 and not shared.options[2].filename
        assert bpy.ops.ssmt.edit_texture_swap_options(**args, action='REMOVE') == {'FINISHED'}
        assert len(shared.options) == 2
        assert bpy.ops.ssmt.choose_texture_swap_image(**args, option_index=1, directory=str(textures),
                                                      filename="Shared blue.png") == {'FINISHED'}
        (output / 'outside.png').write_bytes((textures / 'Shared blue.png').read_bytes())
        for directory, filename in ((output, 'outside.png'), (textures, '../outside.png'),
                                    (output, str(textures / 'detail.png')), (textures, 'missing.png')):
            assert bpy.ops.ssmt.choose_texture_swap_image(**args, option_index=1, directory=str(directory),
                                                          filename=filename) == {'CANCELLED'}
        assert shared.options[1].filename == "Shared blue.png"
        assert bpy.ops.ssmt.edit_texture_swap_options(**args, option_index=1, action='CLEAR') == {'FINISHED'}
        assert not shared.options[1].filename
        shared.options[1].filename = "Shared blue.png"
        default_diffuse = body + "-DiffuseMap"
        shared.options[0].filename = default_diffuse + ".dds"

        detail = swap("detail", "DiffuseMap")
        detail.options[1].filename = "detail.png"
        assert not shared.has_draw_inputs() and len(shared.inputs) == 1
        for name in (body, body + ".second_detail"):
            detail_object = object_nodes[name]
            tree.links.remove(detail_object.outputs[0].links[0])
            tree.links.new(detail_object.outputs[0], detail.inputs[-1])
        assert [s.name for s in detail.inputs] == ['Input 1', 'Input 2', 'Input 3']
        assert [s.is_linked for s in detail.inputs] == [True, True, False]
        assert all(not s.is_multi_input and s.bl_idname == group.inputs[0].bl_idname
                   and s.display_shape == group.inputs[0].display_shape == 'CIRCLE' for s in detail.inputs)
        tree.links.remove(detail.inputs[0].links[0])
        assert not detail.inputs[0].is_linked and detail.has_draw_inputs()
        tree.links.new(object_nodes[body].outputs[0], detail.inputs[-1])  # First socket stays empty through export.
        object_swap = tree.nodes.new('SSMTNode_ObjectSwap')
        object_swap.custom_var_name = "show_detail"
        tree.links.new(detail.outputs[0], object_swap.inputs[1])
        attach(object_swap)

        light = swap("detail", "LightMap")
        light.options[0].filename = "light.png"
        light_object = object_nodes[body + ".light"]
        tree.links.remove(light_object.outputs[0].links[0])
        tree.links.new(light_object.outputs[0], light.inputs[0])
        assert len(light.inputs) == 2
        tree.links.remove(light.inputs[0].links[0])
        assert len(light.inputs) == 1 and not light.has_draw_inputs()
        tree.links.new(light_object.outputs[0], light.inputs[0])
        attach(light)

        check_edit_mode_export(tree, original, extra[0][1], extra[1][1], output, root, props, detail)

        material = tree.nodes.new('SSMTNode_PostProcess_Material')
        material.material_switch_var = "$detail"
        for mode in ("ZZMI", "FIXED", "DHASH", "RABBIT", "EFMITTL"):
            preset = LogicName.ZZMI if mode == "ZZMI" else LogicName.EFMI
            props.standalone_game_preset = preset
            if preset == LogicName.EFMI:
                assert [item[1] for item in node_texture_swap._texture_type_items(shared, bpy.context)] == [
                    "Diffuse", "Normal", "Light",
                ]
            props.use_dhash_texture = mode == "DHASH"
            props.use_rabbitfx_slot = mode == "RABBIT"
            props.use_efmittl_slot = mode == "EFMITTL"
            light.texture_type = "MaterialMap" if mode == "ZZMI" else "LightMap"
            assert bpy.ops.ssmt.generate_mod_blueprint(blueprint_name=tree.name) == {'FINISHED'}, mode
            text = (output / (workspace.name + ".ini")).read_text(encoding="utf-8")
            sections = parse_ini(text)
            whole_ib = sections["TextureOverride_" + (body_ib + "-6-96").replace("-", "_")]
            assert whole_ib.count("if $outfit == 0") == 1 and whole_ib.count("elif $outfit == 1") == 1, whole_ib
            assert "TextureSwapActive" not in text and "CommandListTextureSwap" not in text
            assert "ResourceTextureSwapSelected" not in text and "ResourceTextureSwapImage" not in text
            assert text.count("[Resource-" + default_diffuse + "]") == 1
            assert sections["Resource-Shared_blue"][0] == "filename = Textures/Shared blue.png"
            assert "global persist $detail = 0" in sections["Constants"]
            assert "condition = $active0 == 1" in sections["Keydetail"]
            assert "$detail = 0,1," in sections["Keydetail"]
            assert "global $active0" in sections["Constants"]
            assert sum(line == "post $active0 = 0" for line in sections["Present"]) == 1
            assert "if $show_detail == 1" in text
            if mode == "FIXED":
                destinations = {"ps-t3": "diffuse", "ps-t5": "light", "ps-t6": "material"}
            elif mode == "DHASH":
                suffixes = {"Diffuse": "diffuse", "Light": "light", "MaterialMap": "material"}
                destinations = {"ps-t[" + name + "]": suffixes[name.rsplit("_", 1)[1]] for name in sections
                                if name.startswith("Filter_Component0_") and name.rsplit("_", 1)[1] in suffixes}
                assert len(destinations) == 3, destinations
            else:
                namespace = {"ZZMI": "ZZMI", "RABBIT": "RabbitFx", "EFMITTL": "EFMITTL"}[mode]
                destinations = {f"Resource\\{namespace}\\{role}": role.removesuffix("Map").lower()
                                for role in ("Diffuse", "LightMap", "MaterialMap")}
                if mode != "ZZMI":
                    destinations["ps-t6"] = "material"
            body_section = "TextureOverride_" + body.replace("-", "_")
            before = sections[body_section]
            assert sum(line == "if $detail == 1" for line in before) == 2
            assert any(line.split(" = ")[0] in destinations and line.endswith("Resource-detail") for line in before), mode
            if mode != "DHASH":
                assert "run = SnapshotInitialTextures" not in before and "run = RestoreInitialTextures" not in before
            else:
                assert before.count("run = SnapshotInitialTextures") == 1
            local_draws = [index for index, line in enumerate(before) if "[texture_swap]" in line]
            assert len(local_draws) == 3
            for start in local_draws:
                end = next(index for index in range(start + 1, len(before))
                           if before[index].startswith(("drawindexed =", "drawindexedinstanced =")))
                if mode == "DHASH":
                    assert before[end + 1] == "run = RestoreInitialTextures"
                elif mode != "FIXED":
                    assert before[start:end].count(f"run = CommandList\\{namespace}\\SetTextures") == 1
            after = material._strip_generated_material_lines(before)
            assert after == before
            sections[body_section] = after
            for option in (0, 1):
                selected = _drawn_textures(sections, body_section,
                                           {"$outfit": 1, "$detail": option, "$show_detail": 1}, destinations,
                                           restore=mode == "DHASH")
                assert len(selected) == 4, selected
                assert ".ordinary" in selected[0][0], selected
                for name, diffuse, lightmap, materialmap in selected:
                    expected_diffuse = "detail.png" if option and ".light" not in name and ".ordinary" not in name else "Shared blue.png"
                    assert diffuse == expected_diffuse, selected
                    assert (lightmap == "light.png") == (mode != "ZZMI" and not option and ".light" in name), selected
                    assert (materialmap == "light.png") == (mode == "ZZMI" and not option and ".light" in name), selected
            hidden = _drawn_textures(sections, body_section,
                                     {"$outfit": 0, "$detail": 1, "$show_detail": 0}, destinations,
                                     restore=mode == "DHASH")
            assert len(hidden) == 2 and all(row[1].endswith("-DiffuseMap.dds") for row in hidden), hidden

        check_translucent_mask_scope(tree, object_nodes, body, light, detail, output, workspace.name + '.ini')
        check_multi_type_node(tree, shared, detail, body, props, output, workspace.name + '.ini')

        # Save both historical socket layouts. Reopening must preserve all source wires and choices.
        light_source = light.inputs[0].links[0].from_socket
        light.inputs.clear()
        tree.links.new(light_source, light.inputs.new("SSMTSocketObject", "Draw"))
        detail.inputs.clear()
        old_multi = detail.inputs.new('SSMTSocketObject', 'Input', use_multi_input=True)
        for name in (body, body + '.second_detail'):
            tree.links.new(object_nodes[name].outputs[0], old_multi)
        old_multi.links[0].is_muted = True
        saved_wires = [(link.from_node.name, link.is_muted) for link in
                       sorted(old_multi.links, key=lambda link: link.multi_input_sort_id, reverse=True)]
        test_blend = root / "texture-swap.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(test_blend))
        tree_name, shared_name, light_name, detail_name = tree.name, shared.name, light.name, detail.name
        bpy.ops.wm.open_mainfile(filepath=str(test_blend), use_scripts=False)
        nodes = bpy.data.node_groups[tree_name].nodes
        assert nodes[shared_name].options[1].filename == "Shared blue.png"
        assert [(g.texture_type, g.options[1].filename) for g in nodes[shared_name].type_groups()] == [
            ('DiffuseMap', 'Shared blue.png'), ('LightMap', 'light.png')]
        assert not nodes[shared_name].has_draw_inputs() and len(nodes[shared_name].inputs) == 1
        assert [s.name for s in nodes[light_name].inputs] == ['Input 1', 'Input 2']
        assert nodes[light_name].inputs[0].links[0].from_node.object_name == body + '.light'
        for _ in range(2):  # Running the handler again must not alter a converted tree.
            inputs = nodes[detail_name].inputs
            assert [s.name for s in inputs] == ['Input 1', 'Input 2', 'Input 3']
            assert all(not s.is_multi_input for s in inputs) and not inputs[-1].is_linked
            assert [(s.links[0].from_node.name, s.links[0].is_muted) for s in list(inputs)[:-1]] == saved_wires
            assert nodes[detail_name].options[1].filename == 'detail.png'
            node_texture_swap._migrate_texture_swap_inputs(None)
    print("BLENDER_TEXTURE_SWAP_REGRESSION=PASS")


main()
