"""Blueprint control for selecting textures by their automatically marked role."""

from pathlib import Path
import os
import re

import bpy
from bpy.app.handlers import persistent
import bpy.utils.previews

from ..common.global_config import GlobalConfig
from ..common.logic_name import LogicName
from ..common.workspace_helper import WorkSpaceHelper
from .node_base import SSMTNodeBase
from .variable_registry import get_used_variable_names, mark_variable_name_used, normalize_variable_name


NODE_TYPE = "SSMTNode_TextureSwap"
TEXTURE_SUFFIXES = {".dds", ".png", ".jpg", ".jpeg", ".bmp"}
TEXTURE_TYPES = (
    ("DiffuseMap", "Diffuse", "", 1),
    ("NormalMap", "Normal", "", 2),
    ("LightMap", "Light", "", 3),
    ("MaterialMap", "Material", "", 4),
)
_EFMI_TEXTURE_TYPES = TEXTURE_TYPES[:3]
_TYPE_LABELS = {number: label for _, label, _, number in TEXTURE_TYPES}
_IB_HASH = re.compile(r"[0-9a-f]{8}", re.IGNORECASE | re.ASCII)
_previews = None
_preview_versions = {}


def texture_folder():
    mod_folder = GlobalConfig.path_generate_mod_folder(create=False)
    return Path(bpy.path.abspath(mod_folder)) / "Textures" if mod_folder else None


def _texture_files(folder):
    if folder is not None:
        try:
            for path in folder.iterdir():
                if path.suffix.lower() in TEXTURE_SUFFIXES and path.is_file():
                    yield path
        except OSError:
            return


def _preview(path):
    if _previews is None:
        return 0
    try:
        key = str(path)
        stamp = path.stat().st_mtime_ns
        if _preview_versions.get(key) != stamp:
            if key in _previews:
                del _previews[key]
            _previews.load(key, key, 'IMAGE')
            _preview_versions[key] = stamp
        return _previews[key].icon_id
    except (OSError, KeyError, RuntimeError):
        return 0


def _preset_types():
    preset = GlobalConfig.logic_name or GlobalConfig.get_standalone_logic_name()
    if preset == LogicName.ZZMI:
        return TEXTURE_TYPES
    if preset == LogicName.EFMI:
        return _EFMI_TEXTURE_TYPES
    return ()


def _texture_type_items(group, _context):
    items = _preset_types()
    if group is None or not items or not group.id_data:
        return items
    if isinstance(group, bpy.types.Node):
        node = group
    else:
        node = next((n for n in group.id_data.nodes if n.bl_idname == NODE_TYPE
                     and any(g == group for g in n.extra_types)), None)
        if node is None:
            return items
    taken = {g.get('texture_type', 1) for g in node.type_groups() if g != group}
    current = group.get('texture_type', 1)
    return tuple(item for item in items if item[3] == current or item[3] not in taken)


def _unused_types(node):
    taken = {g.get('texture_type', 1) for g in node.type_groups()}
    return [item for item in _preset_types() if item[3] not in taken]


def _type_property():
    return bpy.props.EnumProperty(name="tex type", items=_texture_type_items, default=1,
                                  translation_context="LoyalToolsTextureType")


def _search_project_ibs(node, context, text):
    workspace = GlobalConfig.path_workspace_folder()
    candidates = set()
    if workspace:
        try:
            candidates.update(Path(path).name.split("-", 1)[0]
                              for path in WorkSpaceHelper.get_submesh_folderpath_list())
        except OSError:
            pass
    scene = getattr(context, "scene", None)
    if scene is not None:
        candidates.update(obj.name.split("-", 1)[0] for obj in scene.objects if obj.type == 'MESH')
    candidates.update(item.draw_ib for item in node.id_data.nodes if item.bl_idname == 'SSMTNode_Object_Info')
    query = text.strip().lower()
    return sorted({value.lower() for value in candidates if _IB_HASH.fullmatch(value) and query in value.lower()})


def _update_option_count(node, _context):
    for group in node.type_groups():
        while len(group.options) < node.option_count:
            group.options.add()
        while len(group.options) > node.option_count:
            group.options.remove(len(group.options) - 1)


def _update_variable(node, context):
    name = normalize_variable_name(node.custom_var_name)
    if node.custom_var_name != name:
        node.custom_var_name = name
    elif name:
        mark_variable_name_used(name, context=context)


def _assign_variable(node, context=None):
    used = get_used_variable_names(context)
    index = 0
    while f"textureswap{index}" in used:
        index += 1
    node.assigned_variable_name = f"textureswap{index}"
    node.custom_var_name = node.assigned_variable_name


def _operator_node(operator):
    tree = bpy.data.node_groups.get(operator.tree_name)
    node = tree.nodes.get(operator.node_name) if tree else None
    return node if node and node.bl_idname == NODE_TYPE else None


def _target_operator(operator, node, index=0, group_index=0):
    operator.tree_name = node.id_data.name
    operator.node_name = node.name
    operator.option_index = index
    operator.group_index = group_index
    return operator


def _target_option(node, operator):
    if node is not None:
        groups = node.type_groups()
        if operator.group_index < len(groups) and operator.option_index < len(groups[operator.group_index].options):
            return groups[operator.group_index].options[operator.option_index]
    return None


class SSMTTextureSwapOption(bpy.types.PropertyGroup):
    filename: bpy.props.StringProperty(name="贴图文件名")


class SSMTTextureSwapType(bpy.types.PropertyGroup):
    texture_type: _type_property()
    options: bpy.props.CollectionProperty(type=SSMTTextureSwapOption)


def _picker_file(directory, filename):
    folder = texture_folder()
    if not folder or not filename or Path(filename).name != filename:
        return None
    path = Path(directory) / filename
    try:
        if path.suffix.lower() in TEXTURE_SUFFIXES and path.parent.resolve() == folder.resolve() and path.is_file():
            return path
    except OSError:
        pass
    return None


class SSMT_OT_ChooseTextureSwapImage(bpy.types.Operator):
    bl_idname = "ssmt.choose_texture_swap_image"
    bl_label = "选择贴图"
    bl_description = "单击预览，双击选用贴图"
    bl_options = {'INTERNAL', 'UNDO'}

    tree_name: bpy.props.StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    node_name: bpy.props.StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    option_index: bpy.props.IntProperty(min=0, options={'HIDDEN', 'SKIP_SAVE'})
    group_index: bpy.props.IntProperty(min=0, options={'HIDDEN', 'SKIP_SAVE'})
    directory: bpy.props.StringProperty(subtype='DIR_PATH', options={'HIDDEN', 'SKIP_SAVE'})
    filename: bpy.props.StringProperty(subtype='FILE_NAME', options={'HIDDEN', 'SKIP_SAVE'})
    filter_glob: bpy.props.StringProperty(default=";".join("*" + ext for ext in sorted(TEXTURE_SUFFIXES)),
                                          options={'HIDDEN', 'SKIP_SAVE'})
    display_type: bpy.props.EnumProperty(
        items=tuple((e.identifier, e.name, e.description, e.value) for e in
                    bpy.types.FileSelectParams.bl_rna.properties['display_type'].enum_items),
        default='THUMBNAIL', options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        option = _target_option(_operator_node(self), self)
        if option is None:
            return {'CANCELLED'}
        folder = texture_folder()
        if next(_texture_files(folder), None) is None:
            self.report({'INFO'}, "当前导出目录的 Textures 中没有可选贴图。")
            return {'CANCELLED'}
        self.directory = str(folder)
        self.filename = option.filename
        self._target = self._target_identity(option)
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def _target_identity(self, option):
        group = _operator_node(self).type_groups()[self.group_index]
        return option.as_pointer(), group.get('texture_type', 1)

    def draw(self, context):
        params = context.space_data.params
        entry = context.active_file
        filename = entry.relative_path if entry else params.filename
        path = _picker_file(os.fsdecode(params.directory), filename)
        if path is None:
            return
        self.layout.label(text=path.name, translate=False)
        icon_id = _preview(path)
        if icon_id:
            # Match the region as the user drags its divider, also on high-DPI displays.
            unit = 20 * context.preferences.system.ui_scale
            size = min(context.region.width, context.region.height)
            self.layout.template_icon(icon_value=icon_id, scale=max(1.0, size / unit - 2))

    def execute(self, context):
        option = _target_option(_operator_node(self), self)
        if option is None or (hasattr(self, '_target') and self._target != self._target_identity(option)):
            return {'CANCELLED'}
        path = _picker_file(self.directory, self.filename)
        if path is None:
            self.report({'WARNING'}, "请选择当前导出目录 Textures 中的贴图。")
            return {'CANCELLED'}
        option.filename = path.name
        return {'FINISHED'}


class SSMT_OT_EditTextureSwapOptions(bpy.types.Operator):
    bl_idname = "ssmt.edit_texture_swap_options"
    bl_label = "修改贴图选项"
    bl_options = {'INTERNAL', 'UNDO'}

    tree_name: bpy.props.StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    node_name: bpy.props.StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    option_index: bpy.props.IntProperty(min=0, options={'HIDDEN', 'SKIP_SAVE'})
    group_index: bpy.props.IntProperty(min=0, options={'HIDDEN', 'SKIP_SAVE'})
    action: bpy.props.EnumProperty(items=(('ADD', "增加选项", ""), ('REMOVE', "减少选项", ""),
                                         ('CLEAR', "清空贴图", ""), ('ADD_TYPE', "添加贴图类型", ""),
                                         ('REMOVE_TYPE', "移除贴图类型", "")), options={'SKIP_SAVE'})

    def execute(self, context):
        node = _operator_node(self)
        if node is None:
            return {'CANCELLED'}
        if self.action == 'ADD':
            node.option_count += 1
        elif self.action == 'REMOVE':
            node.option_count -= 1
        elif self.action == 'ADD_TYPE':
            available = _unused_types(node)
            if not available:
                return {'CANCELLED'}
            group = node.extra_types.add()
            group.texture_type = available[0][0]
            _update_option_count(node, context)
        elif self.action == 'REMOVE_TYPE':
            if not node.extra_types or self.group_index > len(node.extra_types):
                return {'CANCELLED'}
            if self.group_index == 0:
                # The first group lives on the node so old .blend files and scripts still work.
                first = node.extra_types[0]
                node['texture_type'] = first.get('texture_type', 1)
                for option, replacement in zip(node.options, first.options):
                    option.filename = replacement.filename
            node.extra_types.remove(max(0, self.group_index - 1))
        else:
            option = _target_option(node, self)
            if option is None:
                return {'CANCELLED'}
            option.filename = ""
        return {'FINISHED'}


class SSMTNode_TextureSwap(SSMTNodeBase):
    bl_idname = NODE_TYPE
    bl_label = "贴图切换"
    bl_icon = 'IMAGE_DATA'

    ib_hash: bpy.props.StringProperty(name="IB", description="不接 Input 时选择要切换的 IB",
                                      search=_search_project_ibs)
    texture_type: _type_property()
    custom_var_name: bpy.props.StringProperty(
        name="变量名",
        description="控制贴图选项的 INI 变量，可与其他贴图切换节点共用",
        update=_update_variable,
    )
    assigned_variable_name: bpy.props.StringProperty(options={'HIDDEN'})
    hotkey: bpy.props.StringProperty(name="按键", description="在游戏中依次切换选项",
                                     default="No_Modifiers Numpad4")
    option_count: bpy.props.IntProperty(name="选项数量", min=1, max=1024, default=2, update=_update_option_count)
    options: bpy.props.CollectionProperty(type=SSMTTextureSwapOption)
    extra_types: bpy.props.CollectionProperty(type=SSMTTextureSwapType)

    def type_groups(self):
        return (self, *self.extra_types)

    def init(self, context):
        self.inputs.new("SSMTSocketObject", "Input 1")
        self.outputs.new("SSMTSocketObject", "输出")
        _assign_variable(self, context)
        _update_option_count(self, context)
        self.width = 350

    def copy(self, _node):
        _assign_variable(self)

    def update(self):
        if not self.inputs or self.inputs[0].is_multi_input:
            return  # A saved multi-input socket is converted by the load handler.
        if self.inputs[-1].is_linked:
            self.inputs.new("SSMTSocketObject", f"Input {len(self.inputs) + 1}")
        elif len(self.inputs) > 1 and not self.inputs[-2].is_linked:
            self.inputs.remove(self.inputs[-1])

    def has_draw_inputs(self):
        return any(socket.is_linked for socket in self.inputs)

    def draw_buttons(self, context, layout):
        if not self.has_draw_inputs():
            layout.prop(self, "ib_hash")
        groups = self.type_groups()
        edit = SSMT_OT_EditTextureSwapOptions.bl_idname
        if _preset_types():
            for i, group in enumerate(groups):
                row = layout.row(align=True)
                row.prop(group, "texture_type", text="tex type", translate=False)
                if len(groups) > 1:
                    op = row.operator(edit, text="", icon='REMOVE')
                    _target_operator(op, self, group_index=i).action = 'REMOVE_TYPE'
                if i == 0:
                    add = row.row(align=True)
                    add.enabled = bool(_unused_types(self))
                    _target_operator(add.operator(edit, text="", icon='ADD'), self).action = 'ADD_TYPE'
        layout.prop(self, "custom_var_name")
        layout.prop(self, "hotkey")
        layout.separator()
        layout.label(text="选项数量")
        row = layout.row(align=True)
        row.prop(self, "option_count", text="")
        add = row.row(align=True)
        add.enabled = self.option_count < 1024
        _target_operator(add.operator(edit, text="", icon='ADD'), self).action = 'ADD'
        remove = row.row(align=True)
        remove.enabled = self.option_count > 1
        _target_operator(remove.operator(edit, text="", icon='REMOVE'), self).action = 'REMOVE'

        folder = texture_folder()
        for i, group in enumerate(groups):
            if i:
                layout.separator(factor=0.5)
            split = layout.split(factor=0.19, align=True)
            split.column().label(text=_TYPE_LABELS.get(group.get('texture_type', 1), ''), translate=False)
            self._draw_group_options(split.column(align=True), folder, group, i, edit)

    def _draw_group_options(self, column, folder, group, group_index, edit):
        for index, option in enumerate(group.options):
            row = column.row(align=True)
            index_label = row.row()
            index_label.ui_units_x = 1.55
            index_label.label(text=str(index))
            path = folder / option.filename if folder and option.filename else None
            icon_id = _preview(path) if path else 0
            if icon_id:
                row.template_icon(icon_value=icon_id, scale=1.8)
            icon = 'ERROR' if option.filename and (not path or not path.is_file()) else 'DOWNARROW_HLT'
            picker = row.operator(SSMT_OT_ChooseTextureSwapImage.bl_idname, text=option.filename, icon=icon)
            _target_operator(picker, self, index, group_index)
            if option.filename:
                _target_operator(row.operator(edit, text="", icon='X'), self, index, group_index).action = 'CLEAR'


@persistent
def _migrate_texture_swap_inputs(_unused):
    for tree in bpy.data.node_groups:
        if tree.bl_idname != 'SSMTBlueprintTreeType' or (tree.library and not tree.override_library):
            continue
        for node in tree.nodes:
            if node.bl_idname != NODE_TYPE:
                continue
            if not node.inputs:
                node.inputs.new("SSMTSocketObject", "Input 1")
            first = node.inputs[0]
            if first.is_multi_input:
                # Blender displays the highest sort ID first. Keep that order and each wire's mute state.
                wires = [(link.from_socket, link.is_muted) for link in
                         sorted(first.links, key=lambda link: link.multi_input_sort_id, reverse=True)]
                node.inputs.remove(first)
                node.inputs.new("SSMTSocketObject", "Input 1")
                for source, muted in wires:
                    node.update()
                    tree.links.new(source, node.inputs[-1]).is_muted = muted
            elif first.name != "Input 1":
                # The original Draw socket was single-link. Renaming it preserves its link and identifier.
                first.name = "Input 1"
                if not node.is_property_set("texture_type"):
                    types = {value for _, label, _, value in TEXTURE_TYPES
                             if any(re.search(rf"[-_.]{label}(?:Map)?\d*\.", opt.filename, re.IGNORECASE) for opt in node.options)}
                    if len(types) == 1:
                        node["texture_type"] = types.pop()
            node.update()


def _migrate_open_file():
    _migrate_texture_swap_inputs(None)


classes = (SSMTTextureSwapOption, SSMTTextureSwapType, SSMT_OT_ChooseTextureSwapImage,
           SSMT_OT_EditTextureSwapOptions, SSMTNode_TextureSwap)


def register():
    global _previews
    for cls in classes:
        bpy.utils.register_class(cls)
    _previews = bpy.utils.previews.new()
    bpy.app.handlers.load_post.append(_migrate_texture_swap_inputs)
    # Blender restricts bpy.data during add-on registration. Handle the already open file afterwards.
    bpy.app.timers.register(_migrate_open_file)


def unregister():
    global _previews
    if bpy.app.timers.is_registered(_migrate_open_file):
        bpy.app.timers.unregister(_migrate_open_file)
    bpy.app.handlers.load_post.remove(_migrate_texture_swap_inputs)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    if _previews is not None:
        bpy.utils.previews.remove(_previews)
        _previews = None
    _preview_versions.clear()
