"""Emit scoped texture switches while rendering the blueprint's draw calls."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import chain, groupby
from pathlib import Path
import re

from ..common.m_ini_builder import M_IniSection, M_SectionType
from ..common.m_ini_helper import M_IniHelper
from .node_translucency import MASK_DIFFUSE_A
from .node_texture_swap import NODE_TYPE, TEXTURE_SUFFIXES, texture_folder
from .variable_registry import normalize_variable_name


_ACTIVE = "$active0"
_SNAPSHOT = "run = SnapshotInitialTextures"
_RESTORE = "run = RestoreInitialTextures"


@dataclass(frozen=True)
class _Binding:
    role: str
    target: str
    resource: str
    by_ref: bool

    def assignment(self, resource):
        return f"{self.target} = {'ref ' if self.by_ref else ''}{resource}"


def _binding_lines(bindings):
    groups = defaultdict(list)
    for binding, cases, fallback in bindings:
        groups[tuple(cases)].append((binding, cases, fallback))

    for conditions, group in groups.items():
        for index, condition in enumerate(conditions):
            yield ("if " if index == 0 else "elif ") + condition
            for binding, cases, _ in group:
                yield "  " + binding.assignment(cases[condition])
        defaults = [binding.assignment(binding.resource) for binding, _, fallback in group
                    if fallback and binding.resource]
        if defaults:
            if conditions:
                yield "else"
            yield from (("  " if conditions else "") + line for line in defaults)
        if conditions:
            yield "endif"


@dataclass(frozen=True)
class _TextureDriver:
    command: str
    roles: frozenset[str]
    enabled_in_template: bool


class TextureBindings:
    """A component's usual INI bindings, including the driver that consumes them."""

    def __init__(self, *, has_hash_overrides=False):
        self._entries = []
        self.roles = set()
        self.roles_with_defaults = set()
        self.has_hash_overrides = has_hash_overrides

    def bind(self, role, target, resource, *, by_ref=True):
        self._entries.append(_Binding(role, target, resource, by_ref))
        self.roles.add(role)
        if resource:
            self.roles_with_defaults.add(role)

    def append(self, line):
        self._entries.append(line)

    def add_driver(self, command, targets, *, enabled_in_template):
        for role, target in targets.items():
            if role not in self.roles:
                self.bind(role, target, "")
        self._entries.append(_TextureDriver(command, frozenset(targets), enabled_in_template))

    def lines(self, choices=None, *, diffuse_mask=None):
        choices = choices or {}
        for is_binding, entries in groupby(self._entries, lambda entry: isinstance(entry, _Binding)):
            if is_binding:
                bindings = [(entry, *choices.get(entry.role, ({}, True))) for entry in entries]
                if diffuse_mask is not None and any(entry.role == "DiffuseMap" for entry, _, _ in bindings):
                    bindings.append(diffuse_mask)
                    diffuse_mask = None
                yield from _binding_lines(bindings)
            else:
                for entry in entries:
                    if isinstance(entry, _TextureDriver):
                        if entry.enabled_in_template or entry.roles & choices.keys():
                            yield entry.command
                    else:
                        yield entry


def configured_texture_swaps(blueprint_model):
    from .export_helper import BlueprintExportHelper

    tree = getattr(blueprint_model, "_tree", None)
    if tree is not None:
        for current in (tree, *getattr(blueprint_model, "nested_blueprint_trees", ())):
            for node in current.nodes:
                if (node.bl_idname == NODE_TYPE and not node.mute
                        and any(option.filename for group in node.type_groups() for option in group.options)
                        and BlueprintExportHelper._is_node_connected_to_output(current, node)):
                    yield current, node


@dataclass(frozen=True)
class _TextureSwap:
    key: tuple[str, str]
    variable: str
    hotkey: str
    role: str
    textures: tuple[str, ...]

    @property
    def name(self):
        return self.key[1]


class TextureSwapExport:
    def __init__(self, blueprint_model):
        self._shared = defaultdict(list)
        self._rules = {}
        self._used = set()
        self._resources = {}
        self._saved = set()
        self._keys = {}
        self._external_variables = set()

        draws = getattr(blueprint_model, "ordered_draw_obj_data_model_list", ())
        for current, node in configured_texture_swaps(blueprint_model):
            key = (current.name, node.name)
            variable = normalize_variable_name(node.custom_var_name or node.assigned_variable_name)
            if not variable:
                raise ValueError(f"贴图切换节点「{node.name}」缺少变量名。")
            if "\n" in node.hotkey or "\r" in node.hotkey:
                raise ValueError(f"贴图切换节点「{node.name}」的按键格式无效。")
            rules = []
            for group in node.type_groups():
                textures = tuple(option.filename for option in group.options)
                if not any(textures):
                    continue
                if not group.texture_type:
                    raise ValueError(f"贴图切换节点「{node.name}」的贴图类型不适用于当前游戏预设。")
                rules.append(_TextureSwap(key, "$" + variable, node.hotkey.strip(), group.texture_type, textures))
            self._require_unique_roles(rules, node.name)
            if node.has_draw_inputs():
                if not any(key in draw.texture_swap_keys for draw in draws):
                    continue
            else:
                ib_hash = node.ib_hash.strip().lower()
                if not re.fullmatch(r"[0-9a-f]{8}", ib_hash):
                    raise ValueError(f"贴图切换节点「{node.name}」需要填写八位 IB 哈希。")
                self._shared[ib_hash].extend(rules)
            self._rules[key] = rules

        if not self._rules:
            return
        folder = texture_folder()
        for rule in chain.from_iterable(self._rules.values()):
            self._add_key(rule)
            for filename in rule.textures:
                if not filename:
                    continue
                if (Path(filename).name != filename or "\\" in filename or "/" in filename
                        or "\r" in filename or "\n" in filename
                        or Path(filename).suffix.lower() not in TEXTURE_SUFFIXES):
                    raise ValueError(f"贴图切换节点「{rule.name}」的文件名无效：{filename!r}。")
                if folder is None or not (folder / filename).is_file():
                    raise ValueError(f"贴图切换节点「{rule.name}」在导出 Textures 文件夹找不到「{filename}」。")
        for ib_hash, rules in self._shared.items():
            self._require_unique_roles(rules, ib_hash)
        self._reuse_object_swap_keys(blueprint_model)

    def _add_key(self, rule):
        key = rule.variable.lower()
        if key == _ACTIVE.lower():
            raise ValueError(f"贴图切换节点「{rule.name}」使用了保留变量 {rule.variable}。")
        existing = self._keys.get(key)
        if existing is not None and (
            len(existing.textures) != len(rule.textures)
            or (rule.hotkey and existing.hotkey and rule.hotkey.lower() != existing.hotkey.lower())
        ):
            raise ValueError(f"共用 {rule.variable} 的贴图切换节点需要相同的选项数量和按键。")
        if existing is None or (rule.hotkey and not existing.hotkey):
            self._keys[key] = rule

    def __bool__(self):
        return bool(self._rules)

    def needs_activation(self, rules):
        return any(self._keys[rule.variable.lower()].hotkey and rule.variable.lower() not in self._external_variables
                   for rule in rules)

    def _reuse_object_swap_keys(self, model):
        registry = getattr(model, "_swap_key_registry", None)
        if registry is None:
            return
        for node in registry.swapkey_nodes:
            name = normalize_variable_name(node.custom_var_name or node.assigned_variable_name)
            variable = "$" + name.lower()
            rule = self._keys.get(variable)
            if rule is None:
                continue
            if len(rule.textures) != node.input_slot_count or (
                rule.hotkey and rule.hotkey.lower() != node.hotkey.strip().lower()
            ):
                raise ValueError(f"{rule.variable} 已用于物体切换。共用变量时请对齐选项数量和按键。")
            self._external_variables.add(variable)

    @staticmethod
    def _require_unique_roles(rules, target):
        roles = set()
        for rule in rules:
            if rule.role in roles:
                raise ValueError(f"「{target}」有多组贴图切换同时指定 {rule.role}。")
            roles.add(rule.role)

    def rules_for_draw(self, draw):
        keys = dict.fromkeys(getattr(draw, "texture_swap_keys", ()))
        rules = [rule for key in keys for rule in self._rules.get(key, ())]
        if len(rules) > 1:
            self._require_unique_roles(rules, draw.obj_name)
        return rules

    def section(self, section, ib_hash):
        ib_hash = str(ib_hash).lower()
        return _DrawingSection(self, section, ib_hash, self._shared.get(ib_hash, ()))

    def choices(self, rules):
        choices = {}
        for rule in rules:
            self._used.add((rule.key, rule.role))
            variable = self._keys[rule.variable.lower()].variable
            cases, fallback = choices.get(rule.role, ({}, True))
            if fallback:
                for index, filename in enumerate(rule.textures):
                    condition = f"{variable} == {index}"
                    if filename and condition not in cases:
                        cases[condition] = self._resources.setdefault(filename, f"\0{len(self._resources)}")
                fallback = not all(rule.textures)
            choices[rule.role] = cases, fallback
        return choices

    def _snapshot(self, scope, slots):
        saved = []
        restored = []
        for slot in sorted(set(slots)):
            resource = f"ResourceTextureSwap{scope}Previous{slot.replace('-', '')}"
            self._saved.add(resource)
            saved.append(f"{resource} = ref {slot}")
            restored.append(f"{slot} = ref {resource}")
        return saved, restored

    @staticmethod
    def _standard_section(builder, kind, name):
        for section in builder.ini_section_list:
            if section.SectionType == kind:
                return section
        section = M_IniSection(kind)
        section.SectionName = name
        return section

    @staticmethod
    def _unique_name(base, names):
        name = base
        suffix = 2
        while name.lower() in names:
            name = f"{base}-{suffix}"
            suffix += 1
        names.add(name.lower())
        return name

    def _append_resources(self, builder, names):
        # Resolve names after the standard exporter has declared its own textures.
        files = {}
        for section in builder.ini_section_list:
            resource = ""
            for line in section.SectionLineList:
                stripped = line.strip()
                if stripped.startswith("["):
                    resource = stripped[1:-1] if stripped.lower().startswith("[resource") else ""
                elif resource and re.match(r"filename\s*=", stripped, re.I):
                    path = stripped.split("=", 1)[1].strip().replace("\\", "/").lower()
                    files.setdefault(path, resource)

        resources = M_IniSection(M_SectionType.ResourceTexture)
        references = {}
        for filename, token in self._resources.items():
            path = "Textures/" + filename
            name = files.get(path.lower())
            if not name:
                stem = re.sub(r"[^a-zA-Z0-9_.-]", "_", Path(filename).stem)
                name = self._unique_name("Resource-" + stem, names)
                resources.append(f"[{name}]")
                resources.append(f"filename = {path}")
                resources.new_line()
                files[path.lower()] = name
            references[token] = name
        for section in builder.ini_section_list:
            for index, line in enumerate(section.SectionLineList):
                if "\0" in line:
                    prefix, _, token = line.partition("\0")
                    section.SectionLineList[index] = prefix + references["\0" + token]
        for name in sorted(self._saved):
            resources.append(f"[{name}]")
            resources.new_line()
        builder.append_section(resources)

    def append_ini(self, builder):
        if not self._rules:
            return
        unused = [rule for rule in chain.from_iterable(self._rules.values()) if (rule.key, rule.role) not in self._used]
        if unused:
            names = "、".join(f"{rule.name} ({rule.role})" for rule in unused)
            raise ValueError(f"贴图切换节点「{names}」没有找到对应的绘制或贴图类型标记。")

        constants = self._standard_section(builder, M_SectionType.Constants, "Constants")
        declared = {
            match[1].lower()
            for section in builder.ini_section_list if section.SectionType == M_SectionType.Constants
            for line in section.SectionLineList
            if (match := re.match(r"\s*global\s+(?:persist\s+)?(\$[a-zA-Z0-9_]+)", line, re.I))
        }
        if self.needs_activation(self._keys.values()):
            if _ACTIVE not in declared:
                constants.append("global $active0")
            reset = "post $active0 = 0"
            if not any(line.strip() == reset for section in builder.ini_section_list
                       if section.SectionType == M_SectionType.Present for line in section.SectionLineList):
                present = self._standard_section(builder, M_SectionType.Present, "Present")
                present.append(reset)
                if present not in builder.ini_section_list:
                    builder.append_section(present)

        names = {line.strip()[1:-1].lower() for section in builder.ini_section_list for line in section.SectionLineList
                 if line.strip().startswith("[") and line.strip().endswith("]")}
        keys = M_IniSection(M_SectionType.Key)
        for variable, rule in self._keys.items():
            if variable in self._external_variables:
                continue
            if variable in declared:
                raise ValueError(f"贴图切换变量 {rule.variable} 与现有 INI 变量重名。")
            constants.append(f"global persist {rule.variable} = 0")
            if not rule.hotkey:
                continue
            key_name = self._unique_name("Key" + rule.variable[1:], names)
            keys.append(f"[{key_name}]")
            keys.append(f"condition = {_ACTIVE} == 1")
            keys.append(f"key = {rule.hotkey}")
            keys.append("type = cycle")
            keys.append(f"{rule.variable} = {','.join(map(str, range(len(rule.textures))))},")
            keys.new_line()
        if constants not in builder.ini_section_list:
            builder.append_section(constants)
        builder.append_section(keys)
        self._append_resources(builder, names)


class _DrawingSection:
    def __init__(self, plan, section, ib_hash, shared):
        self.plan = plan
        self.section = section
        self.ib_hash = ib_hash
        self.shared = shared
        self._binding_index = None
        self._bindings = None
        self._rebind_prefix = ()
        self._has_snapshot = False
        self._capture_index = None
        self._has_ordinary = False
        self._has_native = False
        self._bound = False
        self._missing_default = False
        self._activate = False
        self._template_sets_active0 = False
        self._tail = []

    def _append(self, lines):
        for line in lines:
            self.section.append(line)

    def begin(self, bindings, *, has_snapshot=False, capture_index=None, rebind_prefix=(), template_sets_active0=False):
        self._binding_index = len(self.section.SectionLineList)
        self._bindings = bindings
        self._has_snapshot = has_snapshot
        self._capture_index = capture_index
        self._rebind_prefix = rebind_prefix if bindings.has_hash_overrides else ()
        self._template_sets_active0 = template_sets_active0
        self.shared = [rule for rule in self.shared if rule.role in bindings.roles]
        self._missing_default = self._has_unmarked_role(self.shared)

    def remember_geometry(self, slots):
        saved, restore = self.plan._snapshot("Geometry", slots)
        self._append(saved)
        return restore

    def has_draw_override(self, drawcalls):
        return any(self.plan.rules_for_draw(draw) for draw in drawcalls)

    def _rules_for_draw(self, draw):
        rules = self.plan.rules_for_draw(draw)
        for rule in rules:
            if rule.role not in self._bindings.roles:
                raise ValueError(f"贴图切换节点「{rule.name}」找不到 IB {self.ib_hash} 的 {rule.role} 绑定。")
        return rules

    def _has_unmarked_role(self, rules):
        return any(rule.role not in self._bindings.roles_with_defaults for rule in rules)

    def begin_native(self, drawcalls):
        selected = [(draw, self._rules_for_draw(draw)) for draw in drawcalls if self.plan.rules_for_draw(draw)]
        if not selected:
            return
        draw, rules = selected[0]
        condition = draw.get_condition_str()
        if len(selected) != len(drawcalls) or any(
            other_rules != rules or other.get_condition_str() != condition for other, other_rules in selected[1:]
        ):
            raise ValueError(f"IB {self.ib_hash} 保留一条原生绘制，连入的物体需要使用相同的贴图及绘制条件。")
        self._has_native = True
        self._activate = self.plan.needs_activation((*rules, *self.shared))
        self._missing_default |= self._has_unmarked_role(rules)
        lines = self._bindings.lines(self.plan.choices((*rules, *self.shared)))
        if condition:
            self.section.append("if " + condition)
            self._append("  " + line for line in lines)
            self.section.append("else")
            self._append("  " + line for line in self._bindings.lines(self.plan.choices(self.shared)))
        else:
            self._append(lines)
        if condition:
            self.section.append("endif")

    def _partition(self, drawcalls):
        ordinary, overridden = [], []
        for draw in drawcalls:
            (overridden if self.plan.rules_for_draw(draw) else ordinary).append(draw)
        return ordinary, overridden

    def _take_diffuse_mask(self, draw, rules, choices, lines):
        if not draw.translucency or draw.translucency["mask"] != MASK_DIFFUSE_A:
            return None
        diffuse = next((rule for rule in rules if rule.role == "DiffuseMap"), None)
        if diffuse is None:
            return None
        for index, line in enumerate(lines):
            if line.startswith((r"Resource\EFMITTL\Mask = ref ", r"Resource\TTL\TransparencyTex = ref ")):
                target, original = lines.pop(index).split(" = ref ", 1)
                local_cases, fallback = self.plan.choices((diffuse,))["DiffuseMap"]
                # The surface may inherit an IB choice. Its alpha mask still uses the draw's original.
                cases = {condition: local_cases.get(condition, original) for condition in choices["DiffuseMap"][0]}
                return _Binding("DiffuseMap", target, original, True), cases, fallback
        return None

    def _render(self, drawcalls, render_draw, *, local=False, restore_ordinary=False):
        def with_textures(draw):
            rules = self._rules_for_draw(draw) if local else ()
            choices = self.plan.choices((*rules, *self.shared))
            lines = render_draw(draw)
            if rules:
                self._activate |= self.plan.needs_activation((*rules, *self.shared))
                before = []
                if self._bound:
                    if self._has_snapshot:
                        if restore_ordinary:
                            before.append(_RESTORE)
                        before.extend(self._rebind_prefix)
                    elif self._missing_default:
                        before.extend((_RESTORE, *self._rebind_prefix))
                self._bound = True
                self._missing_default |= self._has_unmarked_role(rules)
                mask = self._take_diffuse_mask(draw, rules, choices, lines)
                bindings = list(self._bindings.lines(choices, diffuse_mask=mask))
                if lines and lines[0] == r"run = CommandList\ZZMI\SetTextures" and lines[0] in bindings:
                    lines.pop(0)
                if self._has_snapshot or (restore_ordinary and self._missing_default):
                    lines.append(_RESTORE)
                if restore_ordinary:
                    if self._has_snapshot or self._missing_default:
                        lines.extend(self._rebind_prefix)
                    lines.extend(self._bindings.lines(self.plan.choices(self.shared)))
                return [*before, *bindings, *lines]
            return lines

        return M_IniHelper.format_draw_groups(drawcalls, with_textures, mesh_suffix=" [texture_swap]" if local else "")

    def draw_lines(self, drawcalls, render_draw):
        """Keep the draw ordering within an existing Cross IB shader branch."""
        ordinary, overridden = self._partition(drawcalls)
        self._has_ordinary |= bool(drawcalls)
        self._bound |= bool(drawcalls)
        return self._render(ordinary, render_draw) + self._render(overridden, render_draw, local=True, restore_ordinary=True)

    def append_draws(self, drawcalls, render_draw, tail_bindings=()):
        ordinary, overridden = self._partition(drawcalls)
        self._has_ordinary |= bool(ordinary)
        self._append(self._render(ordinary, render_draw))
        if overridden:
            self._tail.append((overridden, render_draw, tail_bindings))

    def finish(self, *, implicit_draw=False):
        self._bound |= self._has_ordinary
        emit_default = not self._has_native and (self._has_ordinary or not self._tail)
        if self._has_snapshot and self._has_ordinary and self._tail:
            # Finish the shared dHash bindings once before the per-draw bindings start.
            self.section.append(_RESTORE)
        for drawcalls, render_draw, bindings in self._tail:
            self._append(bindings)
            self._append(self._render(drawcalls, render_draw, local=True))

        initial = []
        if self._missing_default and not self._has_snapshot:
            if self._capture_index is None:
                initial.append(_SNAPSHOT)
            self.section.append(("post " if implicit_draw else "") + _RESTORE)
        elif self._has_snapshot and not self._tail:
            self.section.append(_RESTORE)
        if not self._template_sets_active0 and (self._activate or self.plan.needs_activation(self.shared)):
            initial.append("$active0 = 1")
        if emit_default:
            initial.extend(self._bindings.lines(self.plan.choices(self.shared)))
        self.section.SectionLineList[self._binding_index:self._binding_index] = initial
        if self._missing_default and not self._has_snapshot and self._capture_index is not None:
            self.section.SectionLineList.insert(self._capture_index, _SNAPSHOT)
