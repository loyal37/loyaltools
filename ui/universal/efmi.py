from ...blueprint.model import BluePrintModel
from ...common.submesh_model import SubMeshModel
from ...common.drawib_model import DrawIBModel
from dataclasses import dataclass,field
from ...common.global_config import GlobalConfig
from ...common.global_properties import GlobalProterties
from ...blueprint.export_helper import BlueprintExportHelper

from ...common.buffer_export_helper import BufferExportHelper
from ...common.global_key_count_helper import GlobalKeyCountHelper
from ...common.m_ini_helper import M_IniHelper
from ...common.m_ini_helper_gui import M_IniHelperGUI
from ...common.m_ini_builder import M_IniBuilder,M_IniSection, M_SectionType
from ...common.efmi_dissolve import EFMISwitchDissolve
from .export_helper import ExportHelper
from ...utils.timer_utils import TimerUtils
from ...common.efmi_merged_skeleton import (
    audit_exported_global_vgs,
    build_component_private_vg_remap,
    build_lod_missing_bone_substitution,
    build_stale_pool_substitution,
    compute_lod_bone_errors,
    format_id_ranges,
    load_profile,
    normalize_first_vertex,
    resolve_weight_owner_component,
    resolve_physics_anchor,
)
from ...common.object_prefix_helper import ObjectPrefixHelper
from ...common.efmi_merged_texture import (
    copy_merged_auto_textures,
    resolve_merged_auto_textures,
)
from ...efmi_extract.migoto_io.migoto_model.types import DXGI_FORMAT
from ...common.efmi_physics_export import (
    atomic_ini_target,
    base_bone_mask,
    build_anchor_fallback_buffers,
    prepare_physics_plan,
    resolve_animation_anchors,
    resolve_plan_anchors,
    reject_disabled_physics_weights,
    runtime_profile,
    serialize_authoring_records,
    split_runtime_sections,
    validate_object_weights,
    verified_physics_binding,
    write_runtime_files,
)
from ...utils.format_utils import FormatUtils
from ...blueprint.node_translucency import MASK_DIFFUSE_A, MASK_TEXTURE

import os
import copy
import re
import shutil
import bpy
import numpy

# 漫射/光照/法线在 RabbitFX 与 EFMITTL 接口里的名字（Resource\<接口>\<名字>）。
_INTERFACE_TEXTURE_ROLES = {
    "DiffuseMap": "Diffuse",
    "LightMap": "LightMap",
    "NormalMap": "NormalMap",
}
_DHASH_TEXTURE_ROLES = {
    "DiffuseMap": "Diffuse",
    "LightMap": "Light",
    "NormalMap": "Normal",
}


@dataclass
class ExportEFMI:

    blueprint_model:BluePrintModel

    submesh_model_list:list[SubMeshModel] = field(default_factory=list,init=False)
    drawib_model_list:list[DrawIBModel] = field(default_factory=list,init=False)
    dhash_texture_filters:dict = field(default_factory=dict, init=False)
    switch_dissolve: EFMISwitchDissolve = field(default_factory=EFMISwitchDissolve, init=False)

    def _get_tagged_merged_skeleton_unique_strs(self) -> set[str]:
        tagged_unique_strs = set()
        objects = getattr(getattr(bpy, "data", None), "objects", None)
        get_object = getattr(objects, "get", None)
        if not callable(get_object):
            return tagged_unique_strs

        for draw_call_model in self.blueprint_model.ordered_draw_obj_data_model_list:
            obj = get_object(draw_call_model.get_blender_obj_name())
            if obj is not None and bool(obj.get("LoyalTools:EFMIMergedSkeleton", False)):
                tagged_unique_strs.add(draw_call_model.get_unique_str())
        return tagged_unique_strs

    def __post_init__(self):
        self.cross_ib_info_dict = self.blueprint_model.cross_ib_info_dict
        self.cross_ib_method_dict = self.blueprint_model.cross_ib_method_dict
        self.has_cross_ib = self.blueprint_model.has_cross_ib
        self.cross_ib_mapping_objects = self.blueprint_model.cross_ib_mapping_objects
        self.cross_ib_vb_condition_mapping = self.blueprint_model.cross_ib_vb_condition_mapping
        self.cross_ib_source_to_target_dict = self.blueprint_model.cross_ib_source_to_target_dict
        self.cross_ib_object_vb_condition = self.blueprint_model.cross_ib_object_vb_condition
        self.cross_ib_target_info = self.blueprint_model.cross_ib_target_info
        self.cross_ib_match_mode = self.blueprint_model.cross_ib_match_mode
        self.cross_ib_object_names = self.blueprint_model.cross_ib_object_names

        cross_ib_methods = {
            method for method in self.cross_ib_method_dict.values() if method
        }
        explicit_merged_skeleton = 'MERGED_SKELETON' in cross_ib_methods
        if explicit_merged_skeleton and cross_ib_methods != {'MERGED_SKELETON'}:
            raise ValueError(
                "同一次 EFMI 导出不能混用“一般跨 IB”和“骨骼合并”。"
                "请把蓝图中的 Cross IB 节点统一切换为同一种方式。"
            )

        tree = getattr(self.blueprint_model, "_tree", None)
        tree_merged_skeleton = bool(
            tree.get("LoyalTools:EFMIMergedSkeleton", False)
            if tree is not None and callable(getattr(tree, "get", None))
            else False
        )
        tagged_merged_unique_strs = self._get_tagged_merged_skeleton_unique_strs()
        automatic_merged_skeleton = (
            tree_merged_skeleton or bool(tagged_merged_unique_strs)
        )
        if (
            automatic_merged_skeleton
            and cross_ib_methods
            and cross_ib_methods != {'MERGED_SKELETON'}
        ):
            raise ValueError(
                "当前蓝图包含骨骼合并物体，但 Cross IB 节点仍为“一般跨 IB”。"
                "请将节点切换为“骨骼合并”，或改用普通流程导入的物体。"
            )

        self.merged_skeleton_mode = (
            explicit_merged_skeleton or automatic_merged_skeleton
        )
        if not self.merged_skeleton_mode and any(
            draw_call_model.translucency
            for draw_call_model in self.blueprint_model.ordered_draw_obj_data_model_list
        ):
            raise ValueError("半透明节点只支持 EFMI 骨骼合并导出。")
        self.merged_skeleton_profile = None
        self.merged_connected_cpu_unique_strs = set()
        merged_gpu_unique_strs = None
        if self.merged_skeleton_mode:
            self.merged_skeleton_profile = load_profile(
                GlobalConfig.path_workspace_folder(), required=True
            )
            merged_gpu_unique_strs = {
                component["unique_str"]
                for component in self.merged_skeleton_profile["components"]
                if not component["cpu_posed"]
            }
            merged_profile_unique_strs = {
                component["unique_str"]
                for component in self.merged_skeleton_profile["components"]
            }
            exported_unique_strs = {
                draw_call_model.get_unique_str()
                for draw_call_model in self.blueprint_model.ordered_draw_obj_data_model_list
            }
            unexpected_unique_strs = sorted(
                exported_unique_strs - merged_profile_unique_strs
            )
            if unexpected_unique_strs:
                raise ValueError(
                    "蓝图包含不属于当前骨骼合并 profile 的子网格: "
                    + ", ".join(unexpected_unique_strs)
                )
            self.merged_connected_cpu_unique_strs = (
                exported_unique_strs - merged_gpu_unique_strs
            )
            if self.merged_connected_cpu_unique_strs:
                print(
                    "[EFMI骨骼合并] 蓝图中已连接的 CPU posed 组件"
                    "将保留组件入口、贴图和游戏原网格绘制: "
                    + ", ".join(sorted(self.merged_connected_cpu_unique_strs))
                )
            detection_reason = []
            if explicit_merged_skeleton:
                detection_reason.append("Cross IB 节点")
            if tree_merged_skeleton:
                detection_reason.append("蓝图标记")
            if tagged_merged_unique_strs:
                detection_reason.append("物体标记")
            print(
                "[EFMI骨骼合并] 已自动启用，依据: "
                + "、".join(detection_reason)
            )

        # Validate the extra bones before writing buffers or an INI.
        self.efmi_physics_plan = None
        self.efmi_physics_runtime = None
        self.efmi_animation_plan = None
        self.efmi_palette_plan = None
        settings = getattr(bpy.context.scene, "loyaltools_efmi_physics", None)
        export_objects = list({
            drawcall.get_blender_obj_name(): bpy.data.objects.get(drawcall.get_blender_obj_name())
            for drawcall in self.blueprint_model.ordered_draw_obj_data_model_list
            if merged_gpu_unique_strs is None or drawcall.get_unique_str() in merged_gpu_unique_strs
        }.values())
        export_objects = [obj for obj in export_objects if obj is not None]
        owned_group_names = {}
        owned_sources = {}
        relevant_physics_objects = False
        if settings is not None and len(settings.objects):
            from ...efmi_physics.rig import is_managed_export_copy
            from ...blueprint.preprocess import PreProcessHelper
            from ...blueprint.preprocess_cache import PreProcessCache
            for obj in export_objects:
                binding = verified_physics_binding(obj, settings, is_export_copy=is_managed_export_copy, allow_inherited=True)
                if binding:
                    owned_group_names[obj.name] = binding[0]
                # Relevance must not imply valid ownership: damaged registered
                # targets still enter strict collection, which reports errors.
                sources = [obj]
                if obj.name in PreProcessHelper.created_copies:
                    sources.extend(PreProcessCache.resolve_source_object(requested)[0]
                                   for requested, target_name in PreProcessHelper.original_to_copy_map.items()
                                   if target_name == obj.name)
                if binding:
                    # A copied registry UID proves which group names are
                    # reserved, but it does not make the original registry
                    # mesh the selected duplicate's preprocessing source.
                    owned_sources[obj.name] = next((source for source in sources[1:] if source is not None), obj)
                if any(entry.object is not None and entry.object in sources for entry in settings.objects):
                    relevant_physics_objects = True
                if obj.get("LoyalTools:EFMIPhysicsObject") and obj.get("LoyalTools:EFMIPhysicsOwnedGroups"):
                    relevant_physics_objects = True
        if self.merged_skeleton_mode and settings is not None and settings.enabled and relevant_physics_objects:
            from ...efmi_physics.rig import collect_export_records
            records = collect_export_records(bpy.context.scene, export_objects, self.merged_skeleton_profile)
            self.efmi_physics_plan = prepare_physics_plan(
                records, self.merged_skeleton_profile,
                mirror_x=GlobalProterties.enable_non_mirror_workflow(),
            )
        else:
            # OFF performs no authoring collection/migration or physics output.
            # Reject nonzero reserved weights before any export file can change.
            reject_disabled_physics_weights(
                export_objects, owned_group_names=owned_group_names, owned_sources=owned_sources,
                merged_mode=self.merged_skeleton_mode,
            )
        if export_objects or getattr(self, "merged_connected_cpu_unique_strs", ()):
            self._prepare_extra_bone_export(export_objects, settings, relevant_physics_objects)
        self.submesh_model_list = ExportHelper.parse_submesh_model_list_from_blueprint_model(
            self.blueprint_model,
            efmi_merged_skeleton=self.merged_skeleton_mode,
            efmi_merged_skeleton_unique_strs=merged_gpu_unique_strs,
            efmi_physics_plan=self.efmi_palette_plan,
        )
        # EFMI 直接复用已经解析好的 SubMeshModel，避免同一轮导出把几何解析做两遍。
        self.drawib_model_list = ExportHelper.parse_drawib_model_list_from_submesh_model_list(
            submesh_model_list=self.submesh_model_list,
            combine_ib=False,
        )
        self.merged_auto_texture_binding_dict = {}
        self.merged_lod_variant_buffers = {}
        self.merged_lod_blend_remaps = {}
        self.merged_private_vg_rewrite_stats = {}
        self.efmi_physics_fallback_buffers = {}
        if self.merged_skeleton_mode:
            self._prepare_merged_component_blend_buffers()
            self._build_merged_lod_export_buffers()
            if self.efmi_palette_plan:
                self._build_physics_fallback_buffers()
        self.switch_dissolve.calibrate(self.submesh_model_list, self._source_category_element_offset)
        print("SubMeshModel列表初始化完成，共有 " + str(len(self.submesh_model_list)) + " 个SubMeshModel")

        print(f"[CrossIB EFMI] 初始化: has_cross_ib={self.has_cross_ib}")
        print(f"[CrossIB EFMI] cross_ib_info_dict={self.cross_ib_info_dict}")
        print(f"[CrossIB EFMI] cross_ib_object_names={self.cross_ib_object_names}")
        print(f"[CrossIB EFMI] cross_ib_mapping_objects={self.cross_ib_mapping_objects}")

    def _prepare_extra_bone_export(self, export_objects, settings, relevant_physics_objects):
        cpu_objects = {
            bpy.data.objects.get(drawcall.get_blender_obj_name())
            for drawcall in self.blueprint_model.ordered_draw_obj_data_model_list
            if drawcall.get_unique_str() in self.merged_connected_cpu_unique_strs
        }
        cpu_objects.discard(None)
        physics = self.efmi_physics_plan
        linked_chains = [chain for chain in (physics or {}).get("chains", []) if chain.get("animation_anchor_group")]
        has_animation_attachment = relevant_physics_objects and any(
            chain.animation_anchor_group for entry in settings.objects for chain in entry.chains
        )
        has_animation_groups = any(
            group.name.startswith("EFMI_ANIM_")
            for obj in [*export_objects, *cpu_objects] if obj.type == "MESH"
            for group in obj.vertex_groups
        )
        profile = self.merged_skeleton_profile
        if linked_chains or has_animation_attachment or has_animation_groups:
            from ...efmi_animation.sampling import prepare_animation_plan, validate_animation_support

            validate_animation_support(cpu_objects, None, enabled=False)
            if profile is not None:
                required_groups = {}
                for chain in linked_chains:
                    required_groups.setdefault(chain["source_object_name"], set()).add(chain["animation_anchor_group"])
                self.efmi_animation_plan = prepare_animation_plan(
                    bpy.context.scene, export_objects, profile,
                    mirror_x=GlobalProterties.enable_non_mirror_workflow(),
                    palette_start=physics["extended_bone_count"] if physics else None,
                    required_animation_groups=required_groups,
                )
            else:
                validate_animation_support(export_objects, None, enabled=False)
        if profile is None:
            return

        base = int(profile["bones_count"])
        animation = self.efmi_animation_plan
        if settings is not None and settings.enabled and relevant_physics_objects:
            animation_weights = {mesh["object_name"]: mesh["active_group_names"]
                                 for mesh in animation["meshes"]} if animation else None
            validate_object_weights(export_objects, physics or {
                "base_bone_count": base, "global_to_palette": {}, "meshes": [],
            }, animation_weights=animation_weights)
        if physics or animation:
            object_components = self._extra_bone_draw_components(profile)
            errors = self._get_merged_lod_bone_errors()
            if physics:
                resolve_plan_anchors(
                    physics, profile, object_components, errors, resolve_physics_anchor,
                )
            if animation:
                resolve_animation_anchors(
                    animation, physics, profile, object_components, errors, resolve_physics_anchor,
                )

        if animation:
            physics_groups = physics or {}
            self.efmi_palette_plan = {
                "base_bone_count": base,
                "group_to_palette": {**physics_groups.get("group_to_palette", {}), **animation["group_to_palette"]},
                "global_to_palette": {**physics_groups.get("global_to_palette", {}), **animation["global_to_palette"]},
                "chains": [*physics_groups.get("chains", []), *animation["chains"]],
            }
        else:
            self.efmi_palette_plan = physics
        if self.efmi_palette_plan:
            from ...efmi_physics.runtime import build_physics_runtime

            self.efmi_physics_runtime = build_physics_runtime(
                physics or {"base_bone_count": base}, runtime_profile(profile), animation=animation,
            )
            if physics:
                self.efmi_physics_runtime.files["res/EFMIPhysics/authoring.json"] = serialize_authoring_records(physics)

    def _extra_bone_draw_components(self, profile):
        """Find where each export object draws, including its Cross IB targets."""
        components = {component["unique_str"]: component for component in profile["components"]}
        targets_by_key = {}
        routed_targets = {}
        if self.has_cross_ib:
            for component in components.values():
                if component["cpu_posed"]:
                    continue
                if self.cross_ib_match_mode == "INDEX_COUNT":
                    key = f"indexcount_{component['index_count']}"
                else:
                    key = f"{component['ib_hash']}_{component['first_index']}"
                targets_by_key.setdefault(key, []).append(component)
            for (source_key, target_key), names in self.cross_ib_mapping_objects.items():
                for name in names:
                    routed_targets.setdefault((source_key, name), []).extend(
                        targets_by_key.get(target_key, [None])
                    )

        object_components = {}
        for drawcall in self.blueprint_model.ordered_draw_obj_data_model_list:
            key = self._get_submesh_ib_key(drawcall)
            targets = routed_targets.get((key, drawcall.obj_name))
            if targets is None:
                targets = [components.get(drawcall.get_unique_str())]
            object_components.setdefault(drawcall.get_blender_obj_name(), []).extend(targets)
        return object_components

    def generate_buffer_files(self):
        buf_output_folder = GlobalConfig.path_generatemod_buffer_folder()

        for submesh_model in self.submesh_model_list:
            print("ExportEFMI: 导出SubMeshModel，Unique标识: " + submesh_model.unique_str)

            ib_filename = submesh_model.unique_str + "-Index.buf"
            ib_filepath = os.path.join(buf_output_folder, ib_filename)
            BufferExportHelper.write_buf_ib_r32_uint(submesh_model.ib, ib_filepath)

            for category, category_buf in submesh_model.category_buffer_dict.items():
                category_buf_filename = submesh_model.unique_str + "-" + category + ".buf"
                category_buf_filepath = os.path.join(buf_output_folder, category_buf_filename)
                with open(category_buf_filepath, 'wb') as f:
                    category_buf.tofile(f)

        if self.merged_skeleton_mode:
            for fallback in getattr(self, "efmi_physics_fallback_buffers", {}).values():
                with open(os.path.join(buf_output_folder, fallback["filename"]), "wb") as file:
                    fallback["data"].tofile(file)
            for variant in self.merged_lod_variant_buffers.values():
                filepath = os.path.join(buf_output_folder, variant["filename"])
                with open(filepath, 'wb') as file:
                    variant["data"].tofile(file)
            for remap in self.merged_lod_blend_remaps.values():
                filepath = os.path.join(buf_output_folder, remap["filename"])
                with open(filepath, 'wb') as file:
                    remap["data"].tofile(file)

    def _get_submesh_ib_key(self, submesh_model):
        if self.cross_ib_match_mode == 'INDEX_COUNT':
            return f"indexcount_{submesh_model.match_index_count}"
        else:
            return f"{submesh_model.match_draw_ib}_{submesh_model.match_first_index}"

    def _get_all_cross_ib_identifiers(self):
        all_identifiers = set()

        if self.cross_ib_match_mode == 'INDEX_COUNT':
            for source_key, target_key_list in self.cross_ib_info_dict.items():
                if source_key.startswith('indexcount_'):
                    index_count = source_key.replace('indexcount_', '')
                    all_identifiers.add(index_count)
                for target_key in target_key_list:
                    if target_key.startswith('indexcount_'):
                        index_count = target_key.replace('indexcount_', '')
                        all_identifiers.add(index_count)

            for submesh_model in self.submesh_model_list:
                if submesh_model.match_index_count:
                    all_identifiers.add(submesh_model.match_index_count)
        else:
            for source_ib, target_ib_list in self.cross_ib_info_dict.items():
                source_hash = source_ib.split("_")[0]
                all_identifiers.add(source_hash)
                for target_ib in target_ib_list:
                    target_hash = target_ib.split("_")[0]
                    all_identifiers.add(target_hash)

            for drawib_model in self.drawib_model_list:
                all_identifiers.add(drawib_model.draw_ib)

        return all_identifiers

    def _get_vb_condition_for_mapping(self, source_ib_key, target_ib_key, condition_type='source'):
        mapping_key = (source_ib_key, target_ib_key)
        condition_info = self.cross_ib_vb_condition_mapping.get(mapping_key, {})
        if condition_type == 'source':
            return condition_info.get('source', "if vs == 200 || vs == 201")
        else:
            return condition_info.get('target', "if vs == 202 || vs == 203")

    def _get_vb_condition_for_object(self, obj_name, source_ib_key, target_ib_key, condition_type='source'):
        object_mapping_key = (obj_name, source_ib_key, target_ib_key)
        condition_info = self.cross_ib_object_vb_condition.get(object_mapping_key, {})
        if condition_type == 'source':
            return condition_info.get('source', "if vs == 200 || vs == 201")
        else:
            return condition_info.get('target', "if vs == 202 || vs == 203")

    # 源块分支路由 (依据 fix-efmi-cross-ib skill / 实测有效Mod结构):
    # 200 = 捕获/prepass通道 -> ExtractCaptureCB1 提取, 绑到 vs-cb1
    # 201 = 常规蒙皮/简单阴影通道 -> ExtractCB1 提取, 绑到 vs-cb2
    # 其余编号(含204未知通道)保守沿用旧行为 ExtractCB1 + vs-cb1
    _CROSS_IB_SOURCE_ROUTING = {
        200: ("CustomShader_ExtractCaptureCB1", "vs-cb1"),
        201: ("CustomShader_ExtractCB1", "vs-cb2"),
    }

    # 仅由 "if vs == N [|| vs == M ...]" 组成的简单条件才可安全拆分
    _SIMPLE_VS_CONDITION_PATTERN = re.compile(
        r'^\s*if\s+vs\s*==\s*\d+(?:\s*\|\|\s*vs\s*==\s*\d+)*\s*$'
    )

    def _append_cross_ib_source_branches(self, lines, vb_condition, source_identifier, drawindexed_str_list):
        '''
        生成源块的跨IB分支。
        依据 fix-efmi-cross-ib skill: 合并的 "if vs == 200 || vs == 201" 分支会让
        两条通道共用同一提取shader与CB槽位，导致本体消失/变黑/丢阴影，
        必须按 filter 编号拆成独立分支 (200走CaptureCB1+vs-cb1, 201走CB1+vs-cb2)，
        每个分支内完整复制跨IB绘制命令。
        无法解析的自定义条件保留旧的单分支行为。
        '''
        drawindexed_str_list = [line for line in drawindexed_str_list if line.strip()]

        vs_numbers = []
        if vb_condition and self._SIMPLE_VS_CONDITION_PATTERN.match(vb_condition):
            seen = set()
            for match in re.findall(r'vs\s*==\s*(\d+)', vb_condition):
                vs_number = int(match)
                if vs_number not in seen:
                    seen.add(vs_number)
                    vs_numbers.append(vs_number)

        if vs_numbers:
            for vs_number in vs_numbers:
                extract_shader, cb_slot = self._CROSS_IB_SOURCE_ROUTING.get(
                    vs_number, ("CustomShader_ExtractCB1", "vs-cb1")
                )
                lines.append(f"if vs == {vs_number}")
                lines.append(f"    run = {extract_shader}")
                lines.append(f"    cs-t2 = ResourceID_{source_identifier}")
                lines.append(f"    run = CustomShader_RecordBones_{source_identifier}")
                lines.append(f"    run = CustomShader_RedirectCB1_{source_identifier}")
                lines.append(f"    vs-t0 = ResourceFakeT0_SRV_{source_identifier}")
                lines.append(f"    {cb_slot} = ResourceFakeCB1_{source_identifier}")
                lines.append(";所有需要跨 Ib 的物体引用")
                lines.extend(drawindexed_str_list)
                lines.append("endif")
        else:
            # 自定义/不可解析条件: 保留单分支旧行为 (ExtractCB1 + vs-cb1)
            # 条件为空 (源槽位全部未勾选) 时不能输出孤立的 endif，
            # 此时跳过 if/endif 包裹，绘制命令无条件执行
            has_condition = bool(vb_condition and vb_condition.strip())
            if has_condition:
                lines.append(vb_condition)
            lines.append("    run = CustomShader_ExtractCB1")
            lines.append(f"    cs-t2 = ResourceID_{source_identifier}")
            lines.append(f"    run = CustomShader_RecordBones_{source_identifier}")
            lines.append(f"    run = CustomShader_RedirectCB1_{source_identifier}")
            lines.append(f"    vs-t0 = ResourceFakeT0_SRV_{source_identifier}")
            lines.append(f"    vs-cb1 = ResourceFakeCB1_{source_identifier}")
            lines.append(";所有需要跨 Ib 的物体引用")
            lines.extend(drawindexed_str_list)
            if has_condition:
                lines.append("endif")

    def _split_drawcalls_by_cross_ib(self, drawcall_model_list, source_ib_key=None, target_ib_key=None):
        cross_ib_drawcalls = []
        non_cross_ib_drawcalls = []

        cross_ib_mapping_objects = self.cross_ib_mapping_objects

        for drawcall_model in drawcall_model_list:
            obj_name = drawcall_model.obj_name if hasattr(drawcall_model, 'obj_name') else str(drawcall_model)

            is_cross_ib = False
            if source_ib_key:
                if target_ib_key:
                    mapping_key = (source_ib_key, target_ib_key)
                    if mapping_key in cross_ib_mapping_objects:
                        if obj_name in cross_ib_mapping_objects[mapping_key]:
                            is_cross_ib = True
                else:
                    for (src_key, tgt_key), obj_names in cross_ib_mapping_objects.items():
                        if src_key == source_ib_key and obj_name in obj_names:
                            is_cross_ib = True
                            break
            else:
                if obj_name in self.cross_ib_object_names:
                    is_cross_ib = True

            if is_cross_ib:
                cross_ib_drawcalls.append(drawcall_model)
            else:
                non_cross_ib_drawcalls.append(drawcall_model)

        return cross_ib_drawcalls, non_cross_ib_drawcalls

    def _group_drawcalls_by_cross_ib_target(self, drawcall_model_list, source_ib_key, target_ib_keys):
        grouped = {}
        cross_ib_mapping_objects = self.cross_ib_mapping_objects

        for drawcall_model in drawcall_model_list:
            obj_name = drawcall_model.obj_name if hasattr(drawcall_model, 'obj_name') else str(drawcall_model)

            for target_ib_key in target_ib_keys:
                mapping_key = (source_ib_key, target_ib_key)
                if mapping_key in cross_ib_mapping_objects:
                    if obj_name in cross_ib_mapping_objects[mapping_key]:
                        vb_condition = self._get_vb_condition_for_object(obj_name, source_ib_key, target_ib_key, 'source')
                        group_key = (target_ib_key, vb_condition)
                        if group_key not in grouped:
                            grouped[group_key] = []
                        grouped[group_key].append(drawcall_model)
                        break

        return grouped

    def _generate_cross_ib_block_for_source(self, source_identifier, drawcall_model_list, source_ib_key=None, target_ib_key=None):
        lines = []

        cross_ib_drawcalls, non_cross_ib_drawcalls = self._split_drawcalls_by_cross_ib(
            drawcall_model_list,
            source_ib_key=source_ib_key
        )

        target_ib_keys = self.cross_ib_source_to_target_dict.get(source_ib_key, [])
        if target_ib_key and target_ib_key not in target_ib_keys:
            target_ib_keys.append(target_ib_key)

        grouped_drawcalls = self._group_drawcalls_by_cross_ib_target(cross_ib_drawcalls, source_ib_key, target_ib_keys)

        for (tgt_ib_key, vb_condition), objects in grouped_drawcalls.items():
            if not objects:
                continue

            lines.append(";跨 iB 区域")
            self._append_cross_ib_source_branches(
                lines, vb_condition, source_identifier,
                self._get_instanced_draw_lines(objects),
            )

        lines.append(";不需要跨 Ib 的物体引用")

        if non_cross_ib_drawcalls:
            drawindexed_str_list = self._get_instanced_draw_lines(non_cross_ib_drawcalls)
            for drawindexed_str in drawindexed_str_list:
                if drawindexed_str.strip():
                    lines.append(drawindexed_str)

        lines.append("")
        lines.append(f"post vs-cb1 = null")
        lines.append(f"post vs-cb2 = null")
        lines.append(f"post vs-t0 = null")
        lines.append(f"post cs-t2 = null")

        return lines

    def _add_cross_ib_present_section(self, ini_builder):
        if not self.has_cross_ib:
            return

        present_section = M_IniSection(M_SectionType.CrossIBPresent)
        present_section.append(";特殊追加固定区域")
        present_section.append("[Present]")
        present_section.append("ResourcePrev_SRV = ResourceFakeT0_SRV")
        present_section.new_line()

        present_section.append("[ResourceDumpedCB1_UAV]")
        present_section.append("type = RWStructuredBuffer")
        present_section.append("stride = 16")
        present_section.append("array = 4096")
        present_section.new_line()

        present_section.append("[ResourceDumpedCB1_SRV]")
        present_section.append("type = Buffer")
        present_section.append("stride = 16")
        present_section.append("array = 4096")
        present_section.new_line()

        all_identifiers = self._get_all_cross_ib_identifiers()

        for identifier in sorted(all_identifiers):
            present_section.append(f"[ResourceFakeCB1_UAV_{identifier}]")
            present_section.append("type = RWStructuredBuffer")
            present_section.append("stride = 16")
            present_section.append("array = 4096")
            present_section.new_line()

            present_section.append(f"[ResourceFakeCB1_{identifier}]")
            present_section.append("type = Buffer")
            present_section.append("stride = 16")
            present_section.append("format = R32G32B32A32_UINT")
            present_section.append("array = 4096")
            present_section.new_line()

            present_section.append(f"[ResourceFakeT0_UAV_{identifier}]")
            present_section.append("type = RWStructuredBuffer")
            present_section.append("stride = 16")
            present_section.append("array = 200000")
            present_section.new_line()

            present_section.append(f"[ResourceFakeT0_SRV_{identifier}]")
            present_section.append("type = StructuredBuffer")
            present_section.append("stride = 16")
            present_section.append("array = 200000")
            present_section.new_line()

        present_section.append("[ResourceFakeT0_UAV]")
        present_section.append("type = RWStructuredBuffer")
        present_section.append("stride = 16")
        present_section.append("array = 200000")
        present_section.new_line()

        present_section.append("[ResourceFakeT0_SRV]")
        present_section.append("type = StructuredBuffer")
        present_section.append("stride = 16")
        present_section.append("array = 200000")
        present_section.new_line()

        present_section.append("[ResourcePrev_SRV]")
        present_section.append("type = StructuredBuffer")
        present_section.append("stride = 16")
        present_section.append("array = 200000")
        present_section.new_line()

        present_section.append("[CustomShader_ExtractCB1]")
        present_section.append("vs = ./res/extract_cb1_vs.hlsl")
        present_section.append("ps = ./res/extract_cb1_ps.hlsl")
        present_section.append("ps-u7 = ResourceDumpedCB1_UAV")
        present_section.append("depth_enable = false")
        present_section.append("blend = ADD SRC_ALPHA INV_SRC_ALPHA")
        present_section.append("cull = none")
        present_section.append("topology = point_list")
        present_section.append("draw = 4096, 0")
        present_section.append("ps-u7 = null")
        present_section.append("ResourceDumpedCB1_SRV = copy ResourceDumpedCB1_UAV")
        present_section.new_line()

        # 200 捕获通道专用提取shader (capture cbuffer 位于 register(b1)，
        # 见 res/extract_capture_cb1_vs.hlsl；依据 fix-efmi-cross-ib skill)
        present_section.append("[CustomShader_ExtractCaptureCB1]")
        present_section.append("vs = ./res/extract_capture_cb1_vs.hlsl")
        present_section.append("ps = ./res/extract_cb1_ps.hlsl")
        present_section.append("ps-u7 = ResourceDumpedCB1_UAV")
        present_section.append("depth_enable = false")
        present_section.append("blend = ADD SRC_ALPHA INV_SRC_ALPHA")
        present_section.append("cull = none")
        present_section.append("topology = point_list")
        present_section.append("draw = 4096, 0")
        present_section.append("ps-u7 = null")
        present_section.append("ResourceDumpedCB1_SRV = copy ResourceDumpedCB1_UAV")
        present_section.new_line()

        for identifier in sorted(all_identifiers):
            present_section.append(f"[CustomShader_RecordBones_{identifier}]")
            present_section.append("cs = ./res/record_bones_cs.hlsl")
            present_section.append("cs-t0 = vs-t0")
            present_section.append("cs-t1 = ResourceDumpedCB1_SRV")
            present_section.append(f"cs-u1 = ResourceFakeT0_UAV_{identifier}")
            present_section.append("dispatch = 12, 1, 1")
            present_section.append("cs-u1 = null")
            present_section.append("cs-t0 = null")
            present_section.append("cs-t1 = null")
            present_section.append(f"ResourceFakeT0_SRV_{identifier} = copy ResourceFakeT0_UAV_{identifier}")
            present_section.new_line()

            present_section.append(f"[CustomShader_RedirectCB1_{identifier}]")
            present_section.append("cs = ./res/redirect_cb1_cs.hlsl")
            present_section.append("cs-t0 = ResourceDumpedCB1_SRV")
            present_section.append(f"ResourceFakeCB1_UAV_{identifier} = copy ResourceDumpedCB1_SRV")
            present_section.append(f"cs-u0 = ResourceFakeCB1_UAV_{identifier}")
            present_section.append("dispatch = 4, 1, 1")
            present_section.append("cs-u0 = null")
            present_section.append("cs-t0 = null")
            present_section.append(f"ResourceFakeCB1_{identifier} = copy ResourceFakeCB1_UAV_{identifier}")
            present_section.new_line()

        # VS Hash -> filter_index 路由基线 (fix-efmi-cross-ib skill hash-routing.md，
        # 与实测有效Mod一致；200=捕获/prepass提取CB1, 201=常规蒙皮/简单阴影提取CB2,
        # 202/203=跨IB回放通道(经vs-cb2回放), 204=已知但暂不处理的通道)
        shader_overrides = [
            ("ShaderOverridevs1000", "f11c7e1dbf876a69", "200"),
            ("ShaderOverridevs1001", "303f45d5266d0369", "201"),
            ("ShaderOverridevs1002", "7b3a141f99cd9b39", "201"),
            ("ShaderOverridevs1003", "1479b2b594b9c91a", "202"),
            ("ShaderOverridevs1004", "c6e55aaa8f4b3218", "202"),
            ("ShaderOverridevs1005", "784f11ae11c97112", "203"),
            ("ShaderOverridevs1006", "f1b10202c73c72c3", "204"),
            ("ShaderOverridevs1007", "12ad3cc5f56f853c", "204"),
            ("ShaderOverridevs1008", "86cb3bc0a3e2e013", "204"),
            ("ShaderOverridevs1009", "906a3976f3e33cfb", "204"),
            ("ShaderOverridevs1010", "0ba16985f9f74f8d", "204"),
            ("ShaderOverridevs1011", "06c94dd56f447210", "204"),
            ("ShaderOverridevs1012", "f47b1f797f5831d0", "204"),
        ]

        for name, hash_val, filter_idx in shader_overrides:
            present_section.append(f"[{name}]")
            present_section.append(f"hash = {hash_val}")
            present_section.append(f"filter_index = {filter_idx}")
            present_section.append("allow_duplicate_hash = overrule")
            present_section.new_line()

        ini_builder.append_section(present_section)

    def _add_cross_ib_resource_id_sections(self, ini_builder):
        if not self.has_cross_ib:
            return

        resource_id_section = M_IniSection(M_SectionType.ResourceID)
        resource_id_section.append(";特殊追加身份证区域")

        all_identifiers = set()

        if self.cross_ib_match_mode == 'INDEX_COUNT':
            for source_key, target_key_list in self.cross_ib_info_dict.items():
                if source_key.startswith('indexcount_'):
                    index_count = source_key.replace('indexcount_', '')
                    all_identifiers.add(index_count)
                for target_key in target_key_list:
                    if target_key.startswith('indexcount_'):
                        index_count = target_key.replace('indexcount_', '')
                        all_identifiers.add(index_count)

            for submesh_model in self.submesh_model_list:
                if submesh_model.match_index_count:
                    all_identifiers.add(submesh_model.match_index_count)
        else:
            for source_ib, target_ib_list in self.cross_ib_info_dict.items():
                source_hash = source_ib.split("_")[0]
                all_identifiers.add(source_hash)
                for target_ib in target_ib_list:
                    target_hash = target_ib.split("_")[0]
                    all_identifiers.add(target_hash)

            for drawib_model in self.drawib_model_list:
                all_identifiers.add(drawib_model.draw_ib)

        sorted_identifiers = sorted(list(all_identifiers))

        for idx, identifier in enumerate(sorted_identifiers):
            resource_id_section.append(f"[ResourceID_{identifier}]")
            resource_id_section.append("type = Buffer")
            resource_id_section.append("format = R32_FLOAT")
            resource_id_section.append(f"data = {idx * 1000}.0")
            resource_id_section.new_line()

        ini_builder.append_section(resource_id_section)

    def _find_source_submesh_by_ib_key(self, source_ib_key):
        for submesh_model in self.submesh_model_list:
            submesh_ib_key = self._get_submesh_ib_key(submesh_model)
            if submesh_ib_key == source_ib_key:
                return submesh_model
        return None

    def _find_source_drawib_by_ib_key(self, source_ib_key):
        if self.cross_ib_match_mode == 'INDEX_COUNT':
            index_count = source_ib_key.replace('indexcount_', '') if source_ib_key.startswith('indexcount_') else None
            if index_count:
                for drawib_model in self.drawib_model_list:
                    for submesh in drawib_model.submesh_model_list:
                        if submesh.match_index_count == index_count:
                            return drawib_model
            return None
        else:
            source_hash = source_ib_key.split("_")[0]
            for drawib_model in self.drawib_model_list:
                if drawib_model.draw_ib == source_hash:
                    return drawib_model
            return None

    @staticmethod
    def _merged_resource_prefix(submesh_model):
        return "Resource_" + submesh_model.unique_str.replace("-", "_")

    def _merged_draw_callback_name(self, component_id):
        command = "CommandList_Draw_Component" + str(component_id)
        runtime = getattr(self, "efmi_physics_runtime", None)
        return runtime.metadata["callback_wrappers"].get(command, command) if runtime else command

    def _get_merged_profile_component(self, unique_str):
        if not self.merged_skeleton_profile:
            return None
        for component in self.merged_skeleton_profile["components"]:
            if component["unique_str"] == unique_str:
                return component
        return None

    @staticmethod
    def _unique_str_from_name(name: str) -> str:
        """Normalize a Blender object/mesh name down to its unique_str prefix."""
        if not name:
            return ""
        prefix_info = ObjectPrefixHelper.extract_prefix_info(name)
        return prefix_info[0] if prefix_info else name

    def _resolve_merged_weight_segments(self, submesh_model):
        """Resolve which component owns the weights of each source object.

        A merged-skeleton object carries two independent identities: the draw it
        is rendered by (the object name) and the component that supplies its
        bone matrices (fixed at import).  Renaming an object so it renders
        through another IB changes only the first one, so the weight owner must
        come from the persistent import marker.  Resolution order is marker ->
        mesh datablock name -> object name, with the object name alone matching
        the historical behaviour for un-renamed projects.

        Returns ``[(component, row_indices_or_None, label), ...]``; a ``None``
        row selection means the component owns the whole buffer.
        """
        profile = self.merged_skeleton_profile
        contexts = list(getattr(submesh_model, "object_export_context_list", []) or [])
        submesh_unique_str = submesh_model.unique_str

        # Fast path: a single source object whose weight owner matches the draw
        # it is exported under. This is every non cross-IB mesh, and it keeps
        # the original whole-buffer numpy rewrite.
        if len(contexts) <= 1:
            context = contexts[0] if contexts else {}
            component, source = resolve_weight_owner_component(
                profile,
                component_id=context.get("efmi_component_id"),
                unique_str_candidates=(
                    self._unique_str_from_name(context.get("efmi_mesh_name", "")),
                    submesh_unique_str,
                ),
            )
            if component is None or component.get("cpu_posed", False):
                return []
            self._report_cross_ib_weight_owner(
                context.get("source_object_name", "") or submesh_unique_str,
                submesh_unique_str,
                component,
                source,
            )
            return [(component, None, submesh_unique_str)]

        segments = []
        for context in contexts:
            object_name = context.get("source_object_name", "") or submesh_unique_str
            component, source = resolve_weight_owner_component(
                profile,
                component_id=context.get("efmi_component_id"),
                unique_str_candidates=(
                    self._unique_str_from_name(context.get("efmi_mesh_name", "")),
                    self._unique_str_from_name(object_name),
                    submesh_unique_str,
                ),
            )
            if component is None or component.get("cpu_posed", False):
                continue
            self._report_cross_ib_weight_owner(
                object_name, submesh_unique_str, component, source
            )
            export_indices = context.get("export_indices")
            if export_indices is None:
                continue
            rows = numpy.asarray(export_indices, dtype=numpy.int64)
            if rows.size == 0:
                continue
            segments.append((component, rows, object_name))
        return segments

    def _report_cross_ib_weight_owner(
        self, object_name, submesh_unique_str, component, source
    ):
        """Log when an object's weight owner differs from the draw it feeds."""
        if component["unique_str"] == submesh_unique_str:
            return
        print(
            "[EFMI骨骼合并] 跨 IB 归属: 物体 " + str(object_name)
            + " 绘制于 " + str(submesh_unique_str)
            + "，权重归属 Component " + str(component["component_id"])
            + " (" + str(component["unique_str"]) + ")，私有池 "
            + str(component["vg_offset"]) + "-"
            + str(int(component["vg_offset"]) + int(component["vg_count"]) - 1)
            + "，来源=" + str(source)
        )

    def _prepare_merged_component_blend_buffers(self):
        """Align exported Blend IDs with EFMI's component-private LoD pools.

        Blender keeps the extraction-time canonical global vertex groups so
        users can transfer weights across IBs naturally.  EFMI captures LoD
        bones into each component's private ``vg_offset`` range, though.  This
        export-only rewrite moves groups supplied by the owning component back
        into that private range while preserving genuine cross-IB groups.

        The rewrite runs per source object, because one draw may carry geometry
        from several components once meshes are renamed to render through
        another IB.
        """
        if not self.merged_skeleton_profile:
            return

        for submesh_model in self.submesh_model_list:
            segments = self._resolve_merged_weight_segments(submesh_model)
            if not segments:
                continue

            game_type = submesh_model.d3d11_game_type
            blend_element = next(
                (
                    element for element in game_type.D3D11ElementList
                    if element.SemanticName == "BLENDINDICES"
                    and int(element.SemanticIndex) == 0
                ),
                None,
            )
            if blend_element is None:
                raise ValueError(
                    submesh_model.unique_str
                    + " 缺少 BLENDINDICES0，无法应用骨骼合并 LOD 私有骨骼映射。"
                )
            if blend_element.Format != "R16G16B16A16_UINT":
                raise ValueError(
                    submesh_model.unique_str + " 的 BLENDINDICES0 格式应为 "
                    "R16G16B16A16_UINT，实际为 " + blend_element.Format + "。"
                )

            category = blend_element.Category
            category_stride = int(game_type.CategoryStrideDict[category])
            category_buffer = numpy.asarray(
                submesh_model.category_buffer_dict[category], dtype=numpy.uint8
            )
            if category_stride <= 0 or category_buffer.size % category_stride:
                raise ValueError(
                    submesh_model.unique_str + " 的 " + category
                    + " 缓冲步长无效，无法重写 BLENDINDICES0。"
                )

            rewritten_buffer = numpy.ascontiguousarray(category_buffer).copy()
            buffer_rows = rewritten_buffer.reshape(-1, category_stride)
            element_offset = self._source_category_element_offset(
                game_type, blend_element
            )
            element_width = int(blend_element.ByteWidth)
            blend_bytes = numpy.ascontiguousarray(
                buffer_rows[:, element_offset:element_offset + element_width]
            )
            blend_values = blend_bytes.view(numpy.uint16).reshape(-1, 4)
            original_values = blend_values.copy()
            vertex_count = int(blend_values.shape[0])

            applied_rewrite_maps = {}
            for component, row_indices, segment_label in segments:
                rewrite_map = build_component_private_vg_remap(component)
                if not rewrite_map:
                    continue
                if row_indices is None:
                    segment_slice = slice(None)
                else:
                    row_indices = row_indices[
                        (row_indices >= 0) & (row_indices < vertex_count)
                    ]
                    if row_indices.size == 0:
                        continue
                    segment_slice = row_indices
                segment_values = blend_values[segment_slice].copy()
                segment_original = original_values[segment_slice]
                for canonical_id, private_id in rewrite_map.items():
                    segment_values[segment_original == canonical_id] = private_id
                blend_values[segment_slice] = segment_values
                applied_rewrite_maps[int(component["component_id"])] = dict(rewrite_map)

            owner_changed_count = int(numpy.count_nonzero(
                blend_values != original_values
            ))
            if owner_changed_count:
                print(
                    "[EFMI骨骼合并] LOD 私有骨骼编号修正: "
                    + submesh_model.unique_str + "，重写 "
                    + str(owner_changed_count) + " 个 BLENDINDICES 通道"
                    + ("。" if len(segments) <= 1
                       else "，覆盖 " + str(len(segments)) + " 个源物体分段。")
                )

            drawing_component = self._get_merged_profile_component(
                submesh_model.unique_str
            )
            active_mask = self._build_active_blend_weight_mask(
                game_type, category, buffer_rows, vertex_count
            )
            active_mask = base_bone_mask(
                blend_values, active_mask,
                getattr(self, "efmi_palette_plan", getattr(self, "efmi_physics_plan", None)),
            )
            substituted_channel_count = self._substitute_stale_pool_vgs(
                submesh_model.unique_str, blend_values, active_mask,
                drawing_component,
            )
            lod_stand_in_channel_count = self._substitute_lod_stand_in_bones(
                submesh_model.unique_str, blend_values, active_mask,
                drawing_component,
            )

            changed_channel_count = int(numpy.count_nonzero(
                blend_values != original_values
            ))
            buffer_rows[:, element_offset:element_offset + element_width] = (
                blend_values.view(numpy.uint8).reshape(-1, element_width)
            )
            submesh_model.category_buffer_dict[category] = rewritten_buffer
            self.merged_private_vg_rewrite_stats[submesh_model.unique_str] = {
                "changed_channel_count": changed_channel_count,
                "rewrite_map": dict(next(iter(applied_rewrite_maps.values()), {}))
                if len(applied_rewrite_maps) == 1 else {},
                "rewrite_map_by_component": applied_rewrite_maps,
                "segment_count": len(segments),
                "stale_pool_substituted_channel_count": substituted_channel_count,
                "lod_stand_in_substituted_channel_count": lod_stand_in_channel_count,
            }

            self._audit_merged_exported_vgs(
                submesh_model.unique_str, blend_values, active_mask,
                drawing_component,
            )

    def _substitute_stale_pool_vgs(
        self, label, blend_values, active_mask, drawing_component
    ):
        """Move weighted bone ids off pools that go stale while the draw is visible.

        Runs after the owner rewrite, so it only sees ids that no owner moved,
        such as the part of a component joined into another object.  Channels
        with zero weight are left untouched.  Returns the changed channel count.
        """
        channel_mask = (
            active_mask if active_mask is not None
            else numpy.ones(blend_values.shape, dtype=bool)
        )
        if not channel_mask.any():
            return 0
        substitution = build_stale_pool_substitution(
            self.merged_skeleton_profile,
            numpy.unique(blend_values[channel_mask]).tolist(),
            drawing_component=drawing_component,
        )
        if not substitution:
            return 0
        current_values = blend_values.copy()
        for stale_id, target_id in substitution.items():
            blend_values[channel_mask & (current_values == stale_id)] = target_id
        changed = int(numpy.count_nonzero(blend_values != current_values))
        print(
            "[EFMI骨骼合并] 远景骨骼池替换: " + label + "，"
            + str(changed) + " 个 BLENDINDICES 通道从远景不刷新的骨骼池 "
            + format_id_ranges(substitution.keys()) + " 改读等价骨骼 "
            + format_id_ranges(substitution.values()) + "。"
        )
        return changed

    def _get_merged_lod_bone_errors(self):
        """Per component and LoD level, how far each bone's remap source lies.

        Computed once per export from the workspace and the LoD preview meshes.
        Without them nothing can be checked and nothing is moved.
        """
        errors = getattr(self, "merged_lod_bone_errors", None)
        if errors is None:
            try:
                errors = compute_lod_bone_errors(
                    GlobalConfig.path_workspace_folder(),
                    self.merged_skeleton_profile,
                )
            except Exception as exc:
                print("[EFMI骨骼合并][警告] 无法核对远景骨骼来源: " + repr(exc))
                errors = {}
            self.merged_lod_bone_errors = errors
        return errors

    def _substitute_lod_stand_in_bones(
        self, label, blend_values, active_mask, drawing_component
    ):
        """Move weighted bone ids whose pool reads a stand-in bone at distance.

        A component's LoD table lists only the bones its own LoD mesh uses, so
        a bone missing there is remapped to the nearest bone that is left.
        When another component's LoD has the bone itself, the weights read
        that component's slot instead: the same bone up close, the right one
        at distance.  Returns the changed channel count.
        """
        channel_mask = (
            active_mask if active_mask is not None
            else numpy.ones(blend_values.shape, dtype=bool)
        )
        if not channel_mask.any():
            return 0
        lod_bone_errors = self._get_merged_lod_bone_errors()
        if not lod_bone_errors:
            return 0
        substitution, unresolved = build_lod_missing_bone_substitution(
            self.merged_skeleton_profile,
            numpy.unique(blend_values[channel_mask]).tolist(),
            drawing_component,
            lod_bone_errors,
        )
        changed = 0
        if substitution:
            current_values = blend_values.copy()
            for stand_in_id, target_id in substitution.items():
                blend_values[channel_mask & (current_values == stand_in_id)] = target_id
            changed = int(numpy.count_nonzero(blend_values != current_values))
            print(
                "[EFMI骨骼合并] 远景缺骨改读: " + label + "，"
                + str(changed) + " 个 BLENDINDICES 通道的骨骼 "
                + format_id_ranges(substitution.keys())
                + " 在所属组件的 LOD 里没有，改读其他组件的同一骨骼 "
                + format_id_ranges(substitution.values()) + "。"
            )
        if unresolved:
            farthest = max(unresolved.values())
            print(
                "[EFMI骨骼合并][警告] " + label + ": 骨骼 "
                + format_id_ranges(unresolved.keys())
                + " 在远景只能由附近的骨骼代替（最远约 "
                + str(round(farthest * 100)) + " cm），没有其他组件的 LOD 提供。"
            )
        return changed

    def _audit_merged_exported_vgs(
        self, label, blend_values, active_mask, drawing_component
    ):
        """Warn about exported bone ids no component reliably supplies.

        Reports only; the export continues so existing projects keep building.
        """
        if active_mask is not None:
            used_values = blend_values[active_mask]
        else:
            used_values = blend_values
        if used_values.size == 0:
            return

        warnings = audit_exported_global_vgs(
            self.merged_skeleton_profile,
            numpy.unique(used_values).tolist(),
            drawing_component_id=(
                drawing_component["component_id"] if drawing_component else None
            ),
            label=label,
        )
        for line in warnings:
            print("[EFMI骨骼合并][警告] " + line)

    def _build_active_blend_weight_mask(
        self, game_type, category, buffer_rows, vertex_count
    ):
        """Mask of BLENDINDICES channels whose weight is non-zero.

        Padding channels normally carry bone 0 with weight 0; ignoring them
        keeps the pool audit free of false positives.  Returns ``None`` when the
        layout has no readable BLENDWEIGHTS0 (implicit components), in which
        case every channel is audited.
        """
        weight_element = next(
            (
                element for element in game_type.D3D11ElementList
                if element.SemanticName in ("BLENDWEIGHT", "BLENDWEIGHTS")
                and int(element.SemanticIndex) == 0
                and element.Category == category
            ),
            None,
        )
        if weight_element is None:
            return None
        try:
            weight_dtype = numpy.dtype(
                FormatUtils.get_nptype_from_format(weight_element.Format)
            )
        except Exception:
            return None
        weight_width = int(weight_element.ByteWidth)
        if weight_dtype.itemsize <= 0 or weight_width % weight_dtype.itemsize:
            return None
        if weight_width // weight_dtype.itemsize != 4:
            return None
        weight_offset = self._source_category_element_offset(
            game_type, weight_element
        )
        weight_values = numpy.ascontiguousarray(
            buffer_rows[:, weight_offset:weight_offset + weight_width]
        ).view(weight_dtype).reshape(-1, 4)
        if weight_values.shape[0] != vertex_count:
            return None
        return weight_values != 0

    @staticmethod
    def _decode_dxgi_values(values, fmt):
        values = numpy.asarray(values)
        if FormatUtils.unorm16_pattern.match(fmt):
            return values.astype(numpy.float32) / 65535.0
        if FormatUtils.unorm8_pattern.match(fmt):
            return values.astype(numpy.float32) / 255.0
        if FormatUtils.snorm16_pattern.match(fmt):
            return numpy.maximum(
                values.astype(numpy.float32) / 32767.0, -1.0
            )
        if FormatUtils.snorm8_pattern.match(fmt):
            return numpy.maximum(
                values.astype(numpy.float32) / 127.0, -1.0
            )
        return values

    @staticmethod
    def _encode_dxgi_values(values, fmt):
        values = numpy.asarray(values)
        if FormatUtils.unorm16_pattern.match(fmt):
            return numpy.rint(numpy.clip(values, 0.0, 1.0) * 65535.0).astype(
                numpy.uint16
            )
        if FormatUtils.unorm8_pattern.match(fmt):
            return numpy.rint(numpy.clip(values, 0.0, 1.0) * 255.0).astype(
                numpy.uint8
            )
        if FormatUtils.snorm16_pattern.match(fmt):
            return numpy.rint(numpy.clip(values, -1.0, 1.0) * 32767.0).astype(
                numpy.int16
            )
        if FormatUtils.snorm8_pattern.match(fmt):
            return numpy.rint(numpy.clip(values, -1.0, 1.0) * 127.0).astype(
                numpy.int8
            )
        return values.astype(FormatUtils.get_nptype_from_format(fmt))

    @staticmethod
    def _resize_semantic_components(values, target_count, semantic_name):
        values = numpy.asarray(values)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        source_count = values.shape[1]
        if source_count == target_count:
            return values
        if source_count > target_count:
            return values[:, :target_count]
        result = numpy.zeros((len(values), target_count), dtype=values.dtype)
        result[:, :source_count] = values
        if semantic_name == "POSITION" and source_count == 3 and target_count >= 4:
            result[:, 3] = 1
        return result

    @staticmethod
    def _source_category_element_offset(game_type, source_element):
        offset = 0
        for element in game_type.D3D11ElementList:
            if element.Category != source_element.Category:
                continue
            if element.ElementName == source_element.ElementName:
                return offset
            offset += int(element.ByteWidth)
        raise ValueError("找不到源顶点语义 " + source_element.ElementName + " 的偏移。")

    def _build_lod_slot_buffer(self, submesh_model, slot, slot_format):
        game_type = submesh_model.d3d11_game_type
        slot_lower = slot.lower()
        slot_elements = [
            element for element in game_type.D3D11ElementList
            if str(element.ExtractSlot).lower() == slot_lower
        ]
        if not slot_elements:
            raise ValueError(
                submesh_model.unique_str + " 缺少 LOD 所需的源槽位 " + slot + "。"
            )
        categories = {element.Category for element in slot_elements}
        if len(categories) != 1:
            raise ValueError(
                submesh_model.unique_str + " 的 " + slot + " 对应多个 LoyalTools 类别。"
            )
        category = next(iter(categories))
        source_stride = int(game_type.CategoryStrideDict[category])
        source_buffer = numpy.asarray(
            submesh_model.category_buffer_dict[category], dtype=numpy.uint8
        )
        if source_stride <= 0 or source_buffer.size % source_stride:
            raise ValueError(
                submesh_model.unique_str + " 的 " + category + " 缓冲步长无效。"
            )
        source_rows = source_buffer.reshape(-1, source_stride)

        semantics = slot_format["semantics"]
        packed_semantics = []
        packed_width = 0
        for semantic in semantics:
            semantic_name = str(semantic["name"]).upper()
            semantic_index = int(semantic.get("index", 0))
            element_name = semantic_name + (str(semantic_index) if semantic_index else "")
            target_format = str(semantic["format"]).upper()
            # Merged Skeleton uses one stable R16x4 skin-index layout for both
            # the base mesh and every LoD. This prevents private/global IDs
            # above 255 from being truncated by an original R8 LoD declaration.
            if semantic_name == "BLENDINDICES" and semantic_index == 0:
                target_format = "R16G16B16A16_UINT"
            target_dtype = numpy.dtype(FormatUtils.get_nptype_from_format(target_format))
            native_target_width = int(FormatUtils.format_size(target_format))
            declared_width = int(semantic.get("stride", 0))
            if semantic_name == "BLENDINDICES" and semantic_index == 0:
                target_width = native_target_width
            else:
                target_width = declared_width or native_target_width
            if target_width <= 0 or target_width % target_dtype.itemsize:
                raise ValueError("LOD 目标格式无效: " + target_format)
            if target_width < native_target_width:
                raise ValueError(
                    element_name + " 的 LOD 语义宽度 " + str(target_width)
                    + " 小于格式宽度 " + str(native_target_width) + "。"
                )

            source_element = game_type.ElementNameD3D11ElementDict.get(element_name)
            use_generated_tbn = (
                semantic_name in {"ENCODEDDATA", "NORMAL"}
                and semantic_index == 0
                and target_format == "R32_UINT"
                and (source_element is None or source_element.Format != "R32_UINT")
            )
            if use_generated_tbn:
                packed_tbn = getattr(submesh_model, "efmi_packed_tbn", None)
                if packed_tbn is None:
                    raise ValueError(
                        submesh_model.unique_str
                        + " 缺少用于 LOD 的 EFMI 打包切线空间数据。"
                    )
                encoded = numpy.ascontiguousarray(packed_tbn, dtype=numpy.uint32)
                if encoded.shape != (len(source_rows), 1):
                    raise ValueError(
                        submesh_model.unique_str + " 的 EFMI 打包切线空间行数无效。"
                    )
                if target_width > native_target_width:
                    padded = numpy.zeros(
                        (len(source_rows), target_width), dtype=numpy.uint8
                    )
                    padded[:, :native_target_width] = encoded.view(
                        numpy.uint8
                    ).reshape(len(source_rows), native_target_width)
                    semantic_bytes = padded
                else:
                    semantic_bytes = encoded.view(numpy.uint8).reshape(
                        len(source_rows), native_target_width
                    )
                packed_semantics.append(semantic_bytes)
                packed_width += target_width
                continue

            if source_element is None:
                # EFMI LODs can request an extra UV layer absent from the main
                # mesh. Match EFMI-Tools' missing-UV default, but only for
                # secondary float2 UVs; required mesh/skin data must still fail.
                # COLOR and UNKNOWN fields are not aliases for these UVs.
                if (
                    semantic_name == "TEXCOORD"
                    and semantic_index > 0
                    and target_format in {"R16G16_FLOAT", "R32G32_FLOAT"}
                ):
                    packed_semantics.append(numpy.zeros(
                        (len(source_rows), target_width), dtype=numpy.uint8
                    ))
                    packed_width += target_width
                    continue
                raise ValueError(
                    submesh_model.unique_str + " 缺少 LOD 语义 " + element_name + "。"
                )
            if source_element.Category != category:
                raise ValueError(element_name + " 不属于 " + slot + " 对应的类别。")

            source_dtype = numpy.dtype(
                FormatUtils.get_nptype_from_format(source_element.Format)
            )
            source_count = int(source_element.ByteWidth) // source_dtype.itemsize
            source_offset = self._source_category_element_offset(
                game_type, source_element
            )
            source_bytes = numpy.ascontiguousarray(
                source_rows[
                    :, source_offset:source_offset + int(source_element.ByteWidth)
                ]
            )
            source_values = source_bytes.view(source_dtype).reshape(
                len(source_rows), source_count
            )
            logical_values = self._decode_dxgi_values(
                source_values, source_element.Format
            )

            target_count = target_width // target_dtype.itemsize
            logical_values = self._resize_semantic_components(
                logical_values, target_count, semantic_name
            )
            encoded = numpy.ascontiguousarray(
                self._encode_dxgi_values(logical_values, target_format)
            )
            packed_semantics.append(
                encoded.view(numpy.uint8).reshape(len(source_rows), target_width)
            )
            packed_width += target_width

        target_stride = packed_width
        target_rows = numpy.zeros(
            (len(source_rows), target_stride), dtype=numpy.uint8
        )
        offset = 0
        for semantic_bytes in packed_semantics:
            width = semantic_bytes.shape[1]
            target_rows[:, offset:offset + width] = semantic_bytes
            offset += width
        return category, target_stride, numpy.ascontiguousarray(target_rows).reshape(-1)

    def _build_merged_lod_export_buffers(self):
        """Build only the alternate vertex layouts and skeleton remaps LoD needs."""
        if not self.merged_skeleton_profile:
            return
        submesh_by_unique = {
            submesh.unique_str: submesh for submesh in self.submesh_model_list
        }
        for component in self.merged_skeleton_profile["components"]:
            if component["cpu_posed"]:
                continue
            component_id = int(component["component_id"])
            unique_str = component["unique_str"]
            submesh = submesh_by_unique.get(unique_str)
            for lod_index, lod in enumerate(component.get("lods", []), start=1):
                for slot, slot_format in lod.get("vb_formats", {}).items():
                    if submesh is None:
                        continue
                    category, stride, data = self._build_lod_slot_buffer(
                        submesh, slot, slot_format
                    )
                    prefix = self._merged_resource_prefix(submesh)
                    key = (unique_str, lod_index, slot.upper())
                    self.merged_lod_variant_buffers[key] = {
                        "resource_name": (
                            prefix + "_" + category + "_LOD" + str(lod_index)
                        ),
                        "filename": (
                            unique_str + "-" + category + "-LOD"
                            + str(lod_index) + ".buf"
                        ),
                        "slot": slot.lower(),
                        "category": category,
                        "stride": stride,
                        "data": data,
                    }

                # The remap is emitted even when the blueprint has no mesh for
                # this component. EFMI's bone importer binds it as cs-t1 when
                # the component's LoD draw captures bones, which bone-only
                # components still do; without it the importer falls back to
                # identity and fills the private pool with the wrong matrices.
                if lod.get("vg_map") or "VB2" in lod.get("vb_formats", {}):
                    vg_count = int(component["vg_count"])
                    vg_map = lod.get("vg_map", {})
                    remap_data = numpy.asarray(
                        [int(vg_map.get(str(vg_id), vg_id)) for vg_id in range(vg_count)],
                        dtype=numpy.uint16,
                    )
                    remap_key = (component_id, lod_index)
                    resource_prefix = "Resource_" + unique_str.replace("-", "_")
                    self.merged_lod_blend_remaps[remap_key] = {
                        "resource_name": (
                            resource_prefix + "_Blend_LOD" + str(lod_index)
                            + "_BlendRemap"
                        ),
                        "filename": (
                            unique_str + "-Blend-LOD" + str(lod_index)
                            + "-BlendRemap.buf"
                        ),
                        "data": remap_data,
                    }

    def _append_merged_level_buffer_bindings(
        self, section, submesh_model, lod_level, indent=""
    ):
        prefix = self._merged_resource_prefix(submesh_model)
        fallback_buffers = getattr(self, "efmi_physics_fallback_buffers", {})
        for category in submesh_model.category_buffer_dict.keys():
            slot = submesh_model.d3d11_game_type.CategoryExtractSlotDict.get(
                category, "unknown_slot"
            )
            variant = self.merged_lod_variant_buffers.get(
                (submesh_model.unique_str, lod_level, str(slot).upper())
            )
            resource_name = (
                variant["resource_name"] if variant else prefix + "_" + category
            )
            fallback = fallback_buffers.get(resource_name)
            if fallback:
                section.append(indent + "if " + fallback.get("ready_condition", self.efmi_physics_runtime.metadata["bound_variable"]))
                section.append(indent + "    " + slot + " = " + resource_name)
                if slot.lower() == "vb0":
                    section.append(indent + "    vb3 = " + resource_name)
                section.append(indent + "else")
                section.append(indent + "    " + slot + " = " + fallback["resource_name"])
                if slot.lower() == "vb0":
                    section.append(indent + "    vb3 = " + fallback["resource_name"])
                section.append(indent + "endif")
            else:
                section.append(indent + slot + " = " + resource_name)
                if slot.lower() == "vb0":
                    section.append(indent + "vb3 = " + resource_name)

    def _build_physics_fallback_buffers(self):
        plan = getattr(self, "efmi_palette_plan", self.efmi_physics_plan)
        animation = getattr(self, "efmi_animation_plan", None)
        fallback_suffix = "ExtraBoneFallback" if animation else "PhysicsFallback"
        palette_chain = {
            int(plan["global_to_palette"][str(global_id)]): chain_index
            for chain_index, chain in enumerate(plan["chains"])
            for global_id in chain["segments"]
        }
        for submesh in self.submesh_model_list:
            game_type = submesh.d3d11_game_type
            buffers = build_anchor_fallback_buffers(
                submesh.category_buffer_dict, game_type, plan,
            )
            if not buffers:
                continue
            prefix = self._merged_resource_prefix(submesh)
            ready_conditions = {}
            for category, data in buffers.items():
                stride = int(game_type.CategoryStrideDict[category])
                used_chains = set()
                if not animation:
                    rows = numpy.asarray(submesh.category_buffer_dict[category], dtype=numpy.uint8).reshape(-1, stride)
                    for element in game_type.D3D11ElementList:
                        if element.Category != category or element.SemanticName != "BLENDINDICES":
                            continue
                        offset = self._source_category_element_offset(game_type, element)
                        values = numpy.ascontiguousarray(rows[:, offset:offset + int(element.ByteWidth)]).view(numpy.uint16).reshape(-1, 4)
                        active = self._build_active_blend_weight_mask(game_type, category, rows, len(rows))
                        used = values if active is None else values[active]
                        used_chains.update(palette_chain[int(value)] for value in numpy.unique(used) if int(value) in palette_chain)
                ready_conditions[category] = " && ".join(
                    [self.efmi_physics_runtime.metadata["bound_variable"]]
                    + [self.efmi_physics_runtime.metadata["chain_ready_variables"][index] for index in sorted(used_chains)]
                )
                original_resource = prefix + "_" + category
                self.efmi_physics_fallback_buffers[original_resource] = {
                    "resource_name": original_resource + "_" + fallback_suffix,
                    "filename": submesh.unique_str + "-" + category + "-" + fallback_suffix + ".buf",
                    "stride": int(submesh.d3d11_game_type.CategoryStrideDict[category]), "data": data,
                    "ready_condition": ready_conditions[category],
                }
            fallback_submesh = copy.copy(submesh)
            fallback_submesh.category_buffer_dict = dict(submesh.category_buffer_dict, **buffers)
            component = self._get_merged_profile_component(submesh.unique_str)
            for lod_level, lod in enumerate(component.get("lods", []), 1):
                for slot, slot_format in lod.get("vb_formats", {}).items():
                    original = self.merged_lod_variant_buffers.get((submesh.unique_str, lod_level, slot.upper()))
                    if not original or original["category"] not in buffers:
                        continue
                    _, stride, data = self._build_lod_slot_buffer(fallback_submesh, slot, slot_format)
                    self.efmi_physics_fallback_buffers[original["resource_name"]] = {
                        "resource_name": original["resource_name"] + "_" + fallback_suffix,
                        "filename": original["filename"][:-4] + "-" + fallback_suffix + ".buf",
                        "stride": stride, "data": data,
                        "ready_condition": ready_conditions[original["category"]],
                    }

    def _append_merged_buffer_bindings(self, section, submesh_model, indent=""):
        prefix = self._merged_resource_prefix(submesh_model)
        section.append(indent + "ib = " + prefix + "_Index")
        component = self._get_merged_profile_component(submesh_model.unique_str)
        lods = component.get("lods", []) if component else []
        if not lods:
            self._append_merged_level_buffer_bindings(
                section, submesh_model, 0, indent=indent
            )
            return
        section.append(indent + "if $lod_level == 0")
        self._append_merged_level_buffer_bindings(
            section, submesh_model, 0, indent=indent + "    "
        )
        for lod_level in range(1, len(lods) + 1):
            section.append(indent + "elif $lod_level == " + str(lod_level))
            self._append_merged_level_buffer_bindings(
                section, submesh_model, lod_level, indent=indent + "    "
            )
        section.append(indent + "endif")

    def _append_merged_slot_texture_bindings(
        self, section, submesh_model, drawib_model, indent=""
    ):
        if GlobalProterties.forbid_auto_texture_ini() or drawib_model is None:
            return
        texture_markup_info_list = self._get_merged_texture_binding_list(
            submesh_model, drawib_model
        )
        self._append_texture_binding_lines(
            section, texture_markup_info_list, indent=indent,
            component_id=(
                self._get_merged_profile_component(submesh_model.unique_str)["component_id"]
                if GlobalProterties.use_dhash_texture() else None
            ),
        )

    def _append_texture_binding_lines(
        self, section, texture_markup_info_list, indent="", component_id=None
    ):
        if GlobalProterties.use_dhash_texture():
            self._append_dhash_texture_bindings(
                section, texture_markup_info_list, component_id, indent
            )
            return
        # RabbitFX 和 EFMITTL 接口只接管这三种贴图，其余贴图仍写固定槽位。
        if GlobalProterties.use_efmittl_slot():
            interface = "EFMITTL"
        elif GlobalProterties.use_rabbitfx_slot():
            interface = "RabbitFx"
        else:
            interface = ""
        if interface:
            role_count = 0
            for texture_info in texture_markup_info_list:
                if getattr(texture_info, "mark_type", "") != "Slot":
                    continue
                role = _INTERFACE_TEXTURE_ROLES.get(texture_info.mark_name)
                if role:
                    section.append(
                        indent + "Resource\\" + interface + "\\" + role
                        + " = ref " + texture_info.get_resource_name()
                    )
                    role_count += 1
            # RabbitFX 一直无条件调用；EFMITTL 没有这三种贴图时不调用。
            if role_count or interface == "RabbitFx":
                section.append(indent + "run = CommandList\\" + interface + "\\SetTextures")
            for texture_info in texture_markup_info_list:
                if getattr(texture_info, "mark_type", "") != "Slot":
                    continue
                if texture_info.mark_name in _INTERFACE_TEXTURE_ROLES:
                    continue
                slot = texture_info.mark_slot
                if slot and not slot.lower().startswith("ps-t"):
                    number = re.search(r"\d+", slot)
                    slot = "ps-t" + (number.group() if number else slot)
                section.append(indent + slot + " = " + texture_info.get_resource_name())
        else:
            for texture_info in texture_markup_info_list:
                if getattr(texture_info, "mark_type", "") != "Slot":
                    continue
                section.append(
                    indent + texture_info.mark_slot + " = " + texture_info.get_resource_name()
                )

    def _append_dhash_texture_bindings(self, section, textures, component_id, indent):
        for texture_info in textures:
            if getattr(texture_info, "mark_type", "") != "Slot":
                continue
            if component_id is None:
                raise ValueError("dHash 贴图缺少组件编号。")
            dhash = str(getattr(texture_info, "source_dhash", "") or "").strip().lower()
            format_name = str(getattr(texture_info, "source_format", "") or "").strip().upper()
            format_name = format_name.removeprefix("DXGI_FORMAT_")
            if not re.fullmatch(r"[0-9a-f]{16}", dhash) or (
                "DXGI_FORMAT_" + format_name not in DXGI_FORMAT.__members__ or format_name == "UNKNOWN"
            ):
                raise ValueError(
                    "Component" + str(component_id) + " 的贴图 " + texture_info.mark_filename
                    + " 缺少有效的原图 dHash/格式。请使用带 dHash 的抓帧重新提取并标记贴图，"
                    "或关闭 dHash纹理。"
                )
            role = _DHASH_TEXTURE_ROLES.get(texture_info.mark_name, texture_info.mark_name)
            if not re.fullmatch(r"[A-Za-z0-9_]+", role):
                raise ValueError("dHash 贴图标记名称无效: " + str(role))
            filter_name = "Filter_Component" + str(component_id) + "_" + role
            filter_key = filter_name.lower()
            definition = (filter_name, format_name, dhash)
            previous = self.dhash_texture_filters.get(filter_key)
            if previous is not None:
                if previous[1:] != definition[1:]:
                    raise ValueError(filter_name + " 对应多张不同原图，请使用不同的贴图标记名称。")
                filter_name = previous[0]
            else:
                self.dhash_texture_filters[filter_key] = definition
            section.append(
                indent + "ps-t[" + filter_name + "] = ref " + texture_info.get_resource_name()
            )

    def _append_dhash_texture_filters(self, ini_builder):
        filters = M_IniSection(M_SectionType.ResourceTexture)
        for name, format_name, dhash in self.dhash_texture_filters.values():
            filters.append("[" + name + "]")
            filters.append("match_format = " + format_name)
            filters.append("match_dhash = " + dhash)
            filters.new_line()
        ini_builder.append_section(filters)

    def _get_merged_profile_texture_binding_list(self, component):
        '''解析没有自定义 SubMesh 的 profile 组件自动贴图。'''
        if GlobalProterties.forbid_auto_texture_ini():
            return []
        unique_str = component["unique_str"]
        cached_bindings = self.merged_auto_texture_binding_dict.get(unique_str)
        if cached_bindings is not None:
            return list(cached_bindings)

        component_folder = os.path.join(
            GlobalConfig.path_workspace_folder(), unique_str
        )
        texture_folder = ""
        try:
            folder_names = sorted(os.listdir(component_folder))
        except OSError:
            folder_names = []
        for folder_name in folder_names:
            if not folder_name.startswith("TYPE_"):
                continue
            candidate = os.path.join(component_folder, folder_name)
            if os.path.isfile(os.path.join(candidate, "TextureSlots.json")):
                texture_folder = candidate
                break

        cached_bindings = (
            resolve_merged_auto_textures(
                texture_folder=texture_folder,
                unique_str=unique_str,
            )
            if texture_folder
            else []
        )
        self.merged_auto_texture_binding_dict[unique_str] = cached_bindings
        if cached_bindings:
            print(
                "[MergedSkeleton] Profile 组件自动贴图 " + unique_str + ": "
                + ", ".join(
                    binding.mark_name + "@" + binding.mark_slot
                    for binding in cached_bindings
                )
            )
        return list(cached_bindings)

    def _get_merged_texture_binding_list(self, submesh_model, drawib_model):
        manual_bindings = drawib_model.get_submesh_texture_markup_info_list(submesh_model)
        if not self.merged_skeleton_mode:
            return manual_bindings

        unique_str = submesh_model.unique_str
        cached_bindings = self.merged_auto_texture_binding_dict.get(unique_str)
        if cached_bindings is None:
            manual_slot_bindings = [
                binding for binding in manual_bindings
                if getattr(binding, "mark_type", "") == "Slot"
            ]
            blocked_map_names = {
                binding.mark_name for binding in manual_slot_bindings
            }
            blocked_slots = {
                binding.mark_slot for binding in manual_slot_bindings
            }
            texture_folder = os.path.join(
                GlobalConfig.path_workspace_folder(),
                unique_str,
                "TYPE_" + submesh_model.d3d11_game_type.GameTypeName,
            )
            cached_bindings = resolve_merged_auto_textures(
                texture_folder=texture_folder,
                unique_str=unique_str,
                blocked_map_names=blocked_map_names,
                blocked_slots=blocked_slots,
            )
            self.merged_auto_texture_binding_dict[unique_str] = cached_bindings
            if cached_bindings:
                print(
                    "[MergedSkeleton] 自动贴图 " + unique_str + ": "
                    + ", ".join(
                        binding.mark_name + "@" + binding.mark_slot
                        for binding in cached_bindings
                    )
                )
        return list(manual_bindings) + list(cached_bindings)

    def _copy_merged_auto_texture_files(self):
        if GlobalProterties.forbid_auto_texture_ini():
            return
        output_folder = GlobalConfig.path_generatemod_texture_folder(draw_ib="MergedSkeleton")
        copied_count = 0
        for bindings in self.merged_auto_texture_binding_dict.values():
            copied_count += copy_merged_auto_textures(bindings, output_folder)
        print(
            "[MergedSkeleton] 自动贴图已准备，组件数: "
            + str(len(self.merged_auto_texture_binding_dict))
            + "，新复制文件: " + str(copied_count)
        )

    def _get_merged_diffuse_resource_name(self, submesh_model, drawib_model):
        '''本组件 CommandList 绑定的导出漫射贴图，没有时返回空字符串。'''
        if GlobalProterties.forbid_auto_texture_ini() or drawib_model is None:
            return ""
        for texture_info in self._get_merged_texture_binding_list(
            submesh_model, drawib_model
        ):
            if (
                getattr(texture_info, "mark_type", "") == "Slot"
                and texture_info.mark_name == "DiffuseMap"
            ):
                return texture_info.get_resource_name()
        return ""

    def _get_merged_translucency_mask_resource(self, drawcall, translucency):
        '''半透明节点 R/G/B 通道用的遮罩贴图：每张只声明一次，导出时复制到 Textures。'''
        source_path = translucency["texture"]
        channel_name = "RGB"[translucency["channel"]]
        if not source_path:
            raise ValueError(
                "半透明节点选择了 " + channel_name + " 通道，但没有填遮罩贴图 ("
                + drawcall.obj_name + ")。"
            )
        if not os.path.isfile(source_path):
            raise ValueError("找不到半透明遮罩贴图: " + source_path)

        filename = os.path.basename(source_path)
        source_key = os.path.normcase(os.path.abspath(source_path))
        record = self.merged_translucency_mask_textures.get(filename.lower())
        if record is not None:
            if record["source_key"] != source_key:
                raise ValueError(
                    "两张不同的半透明遮罩贴图同名，导出到 Textures 会冲突: "
                    + record["source_path"] + " / " + source_path
                )
            return record["resource"]

        used_names = {
            known["resource"] for known in self.merged_translucency_mask_textures.values()
        }
        base_name = "Resource-TTLMask-" + re.sub(
            r"[^0-9A-Za-z_.-]", "_", os.path.splitext(filename)[0]
        )
        resource_name = base_name
        suffix = 2
        while resource_name in used_names:
            resource_name = base_name + "-" + str(suffix)
            suffix += 1
        self.merged_translucency_mask_textures[filename.lower()] = {
            "source_key": source_key,
            "source_path": source_path,
            "filename": filename,
            "resource": resource_name,
        }
        return resource_name

    def _append_merged_translucency_mask_resources(self, ini_builder):
        mask_resources = M_IniSection(M_SectionType.ResourceTexture)
        for record in self.merged_translucency_mask_textures.values():
            mask_resources.append("[" + record["resource"] + "]")
            mask_resources.append("filename = Textures/" + record["filename"])
            mask_resources.new_line()
        ini_builder.append_section(mask_resources)

    def _copy_merged_translucency_mask_textures(self):
        if not self.merged_translucency_mask_textures:
            return
        # 与自动贴图相同：Textures 里已有同名文件时保留，不覆盖。
        output_folder = GlobalConfig.path_generatemod_texture_folder(draw_ib="EFMITTL")
        for record in self.merged_translucency_mask_textures.values():
            target_path = os.path.join(output_folder, record["filename"])
            if os.path.exists(target_path):
                print("[EFMI TTL] 遮罩贴图已在 Textures，保留: " + record["filename"])
                continue
            shutil.copy2(record["source_path"], target_path)
            print("[EFMI TTL] 遮罩贴图已复制: " + record["source_path"])

    def _get_merged_translucent_draw_lines(self, drawcall, diffuse_resource):
        '''把一次 drawindexed 换成 EFMI TTL 的调用；参数在库里每次调用后复位，所以每处都要写。'''
        translucency = drawcall.translucency
        lines = []
        if translucency["mask"] == MASK_DIFFUSE_A:
            # 不写 alpha：库在带遮罩时默认 alpha = 1，完全由 A 通道决定。
            if not diffuse_resource:
                raise ValueError(
                    "半透明节点选择了 A 通道，但 " + drawcall.obj_name
                    + " 所在组件没有导出的漫射贴图 (DiffuseMap)。"
                )
            lines.append("Resource\\EFMITTL\\Mask = ref " + diffuse_resource)
            lines.append("$\\EFMITTL\\mask_channel = 3")
        elif translucency["mask"] == MASK_TEXTURE:
            lines.append(
                "Resource\\EFMITTL\\Mask = ref "
                + self._get_merged_translucency_mask_resource(drawcall, translucency)
            )
            lines.append("$\\EFMITTL\\mask_channel = " + str(translucency["channel"]))
        else:
            alpha = ("%.3f" % float(translucency["alpha"])).rstrip("0").rstrip(".")
            lines.append("$\\EFMITTL\\alpha = " + alpha)
        lines.append("$\\EFMITTL\\count = " + str(drawcall.index_count))
        lines.append("$\\EFMITTL\\first = " + str(drawcall.index_offset))
        lines.append("run = CommandList\\EFMITTL\\Draw")
        lines.append("; EFMI TTL: " + drawcall.get_drawindexed_str())
        self.merged_translucent_draw_names.append(drawcall.obj_name)
        return lines

    def _append_merged_draw_lines(self, section, drawcalls, diffuse_resource=""):
        dissolve = getattr(self, "switch_dissolve", None)
        animated = dissolve is not None and any(dissolve.enabled_for(drawcall) for drawcall in drawcalls)
        if not animated and not any(drawcall.translucency for drawcall in drawcalls):
            for line in M_IniHelper.get_drawindexed_str_list(drawcalls):
                section.append(line)
            return

        # 与 M_IniHelper.get_drawindexed_str_list 相同的条件分组，只把半透明的绘制换成 EFMI TTL 调用。
        if animated:
            groups = dissolve.groups(drawcalls)
        else:
            condition_drawcalls = {}
            for drawcall in drawcalls:
                condition_drawcalls.setdefault(drawcall.get_condition_str(), []).append(drawcall)
            groups = ((condition, False, group) for condition, group in condition_drawcalls.items())
        for condition_str, with_dissolve, condition_group in groups:
            condition = "" if with_dissolve else condition_str
            indent = "  " if condition else ""
            if condition:
                section.append("if " + condition)
            for drawcall in condition_group:
                display_name = str(drawcall.obj_name or getattr(drawcall, "display_name", "") or "")
                section.append(
                    indent + "; [mesh:" + display_name + "] [vertex_count:"
                    + str(drawcall.vertex_count) + "]"
                )
                if drawcall.translucency:
                    draw_lines = self._get_merged_translucent_draw_lines(
                        drawcall, diffuse_resource
                    )
                else:
                    draw_lines = [drawcall.get_drawindexed_str()]
                if with_dissolve:
                    draw_lines = dissolve.draw_lines(
                        drawcall, draw_lines, translucent=bool(drawcall.translucency)
                    )
                for line in draw_lines:
                    section.append(indent + line)
            if condition:
                section.append("endif")
            section.append("")

    def _get_instanced_draw_lines(self, drawcalls):
        dissolve = getattr(self, "switch_dissolve", None)
        if dissolve is None or not any(dissolve.enabled_for(drawcall) for drawcall in drawcalls):
            return M_IniHelper.get_drawindexed_instanced_str_list(drawcalls)
        result = []
        for _, animated, group in dissolve.groups(drawcalls):
            if not animated:
                result.extend(M_IniHelper.get_drawindexed_instanced_str_list(group))
                continue
            for drawcall in group:
                result.append(f"; [mesh:{drawcall.obj_name}] [vertex_count:{drawcall.vertex_count}]")
                result.extend(dissolve.draw_lines(drawcall, [drawcall.get_drawindexed_instanced_str()]))
            result.append("")
        return result

    def _append_merged_incoming_cross_ib_draws(
        self,
        section,
        target_key,
        diffuse_resource="",
    ):
        for source_key in self.cross_ib_target_info.get(target_key, []):
            source_submesh = self._find_source_submesh_by_ib_key(source_key)
            if source_submesh is None:
                continue
            incoming_drawcalls, _ = self._split_drawcalls_by_cross_ib(
                source_submesh.drawcall_model_list,
                source_ib_key=source_key,
                target_ib_key=target_key,
            )
            if not incoming_drawcalls:
                continue
            section.append(
                "; 骨骼合并跨 IB: "
                + source_submesh.unique_str
                + " -> "
                + target_key
            )
            self._append_merged_buffer_bindings(section, source_submesh)
            # 骨骼合并跨 IB 只替换几何。目标组件在本 CommandList
            # 前面已经完成贴图绑定；这里不写任何贴图行即可自然沿用，
            # 也避免重复生成目标贴图或错误恢复源 IB 贴图。
            # 半透明遮罩因此也用目标组件的漫射贴图。
            self._append_merged_draw_lines(
                section, incoming_drawcalls, diffuse_resource
            )

    @staticmethod
    def _merged_entrypoint_signature(source):
        """Use draw parameters, never the extracted mesh's vertex window."""
        return (
            source["ib_hash"],
            int(source["index_count"]),
            int(source["first_index"]),
            normalize_first_vertex(source["first_vertex"])
            if "first_vertex" in source else 0,
        )

    @staticmethod
    def _append_merged_entrypoint_match(section, source, label):
        if "first_vertex" in source:
            first_vertex = normalize_first_vertex(source["first_vertex"])
        else:
            # Older profiles never stored BaseVertexLocation. Zero is only a
            # compatibility assumption, not a property of every game mesh.
            first_vertex = 0
            print(
                "[EFMI骨骼合并][警告] " + label
                + " 缺少原始绘制 first_vertex，暂按 0 限定入口。"
                "请重新提取主帧并更新 LOD 映射以记录真实值；"
                "若原始偏移不是 0，该入口不会替换模型。"
            )
            section.append(
                "; Legacy profile: first_vertex is assumed 0; "
                "re-extract the main frame and refresh LoD mapping to verify."
            )
        section.append("hash = " + source["ib_hash"])
        section.append("match_first_index = " + str(source["first_index"]))
        section.append("match_index_count = " + str(source["index_count"]))
        section.append("match_first_vertex = " + str(first_vertex))

    def _generate_merged_skeleton_ini_file(self):
        self.dhash_texture_filters = {}
        use_dhash = GlobalProterties.use_dhash_texture() and not GlobalProterties.forbid_auto_texture_ini()
        profile = self.merged_skeleton_profile
        if profile is None:
            raise ValueError("缺少 EFMI 骨骼合并工作空间配置。")
        if self.has_cross_ib and self.cross_ib_match_mode != 'INDEX_COUNT':
            raise ValueError("EFMI 骨骼合并 Cross IB 必须使用 IndexCount 识别模式。")

        profile_unique_strs = {
            component["unique_str"] for component in profile["components"]
        }
        unexpected_submeshes = [
            submesh.unique_str
            for submesh in self.submesh_model_list
            if submesh.unique_str not in profile_unique_strs
        ]
        if unexpected_submeshes:
            raise ValueError(
                "蓝图包含不属于当前骨骼合并 profile 的子网格: "
                + ", ".join(unexpected_submeshes)
            )

        cpu_component_keys = {
            "indexcount_" + str(component["index_count"])
            for component in profile["components"]
            if component["cpu_posed"]
        }
        cpu_cross_ib_keys = set()
        for source_key, target_keys in self.cross_ib_info_dict.items():
            if source_key in cpu_component_keys:
                cpu_cross_ib_keys.add(source_key)
            cpu_cross_ib_keys.update(
                target_key for target_key in target_keys
                if target_key in cpu_component_keys
            )
        if cpu_cross_ib_keys:
            raise ValueError(
                "CPU posed 组件不支持骨骼合并跨 IB，自定义映射涉及: "
                + ", ".join(sorted(cpu_cross_ib_keys))
            )

        ini_builder = M_IniBuilder()
        drawib_drawibmodel_dict = {
            drawib_model.draw_ib: drawib_model
            for drawib_model in self.drawib_model_list
        }
        draw_ib_active_index_dict = {
            drawib_model.draw_ib: index
            for index, drawib_model in enumerate(self.drawib_model_list)
        }
        submesh_by_unique = {
            submesh.unique_str: submesh for submesh in self.submesh_model_list
        }
        gpu_components = [
            component for component in profile["components"]
            if not component["cpu_posed"]
        ]
        cpu_components = [
            component for component in profile["components"]
            if component["cpu_posed"]
        ]
        connected_cpu_components = [
            component for component in cpu_components
            if component["unique_str"] in self.merged_connected_cpu_unique_strs
        ]
        disconnected_cpu_components = [
            component for component in cpu_components
            if component["unique_str"] not in self.merged_connected_cpu_unique_strs
        ]
        active_components = [
            component for component in profile["components"]
            if (
                not component["cpu_posed"]
                or component["unique_str"] in self.merged_connected_cpu_unique_strs
            )
        ]
        missing_gpu_components = [
            component for component in gpu_components
            if component["unique_str"] not in submesh_by_unique
        ]
        if missing_gpu_components:
            print(
                "[MergedSkeleton] 蓝图中未包含的 "
                + str(len(missing_gpu_components))
                + " 个 GPU 组件仍生成骨骼合并 EntryPoint，"
                "但不绑定网格资源或发出绘制。"
            )
        if connected_cpu_components:
            print(
                "[MergedSkeleton] " + str(len(connected_cpu_components))
                + " 个已连接 CPU posed 组件将保留 EntryPoint 与贴图，"
                "不绑定自定义网格，并绘制游戏原网格。"
            )
        if disconnected_cpu_components:
            print(
                "[MergedSkeleton] " + str(len(disconnected_cpu_components))
                + " 个未连接 CPU posed 组件不生成 EntryPoint、贴图或资源。"
            )
        workspace_name = GlobalConfig.get_workspace_name().replace('"', "'")

        M_IniHelper.generate_hash_style_texture_ini(
            ini_builder=ini_builder,
            drawib_drawibmodel_dict=drawib_drawibmodel_dict,
        )
        self._integrate_object_swap_ini_hook(ini_builder)

        constants = M_IniSection(M_SectionType.Constants)
        constants.append("[Constants]")
        constants.append("global $required_efmi_version = 1.41")
        constants.append("global $object_guid = " + str(profile["object_guid"]))
        constants.append(
            "global $mesh_vertex_count = "
            + str(sum(submesh.vertex_count for submesh in self.submesh_model_list))
        )
        constants.append("global $component_count = " + str(profile["component_count"]))
        constants.append("global $max_instance_count = " + str(profile["max_instance_count"]))
        constants.append("global $bones_count = " + str(profile["bones_count"]))
        constants.append("global $mod_id = -1000")
        constants.append("global $mod_enabled = 0")
        constants.append("global $object_detected = 0")
        constants.append("global $lod_level = 0")
        constants.append("global $merged_skeleton_initialized = 0")
        ini_builder.append_section(constants)

        present = M_IniSection(M_SectionType.Present)
        present.append("[Present]")
        present.append("if $object_detected")
        present.append("    if $mod_enabled")
        present.append("        post $object_detected = 0")
        present.append("    else")
        present.append("        if $mod_id == -1000")
        present.append("            run = CommandListRegisterMod")
        present.append("        endif")
        present.append("    endif")
        present.append("endif")
        ini_builder.append_section(present)

        command_lists = M_IniSection(M_SectionType.CommandList)
        command_lists.append("[CommandListRegisterMod]")
        command_lists.append("$\\EFMIv1\\required_version = $required_efmi_version")
        command_lists.append("$\\EFMIv1\\object_guid = $object_guid")
        command_lists.append("Resource\\EFMIv1\\ModName = ref ResourceModName")
        command_lists.append("Resource\\EFMIv1\\ModAuthor = ref ResourceModAuthor")
        command_lists.append("Resource\\EFMIv1\\ModDesc = ref ResourceModDesc")
        command_lists.append("Resource\\EFMIv1\\ModLink = ref ResourceModLink")
        command_lists.append("Resource\\EFMIv1\\ModLogo = ref ResourceModLogo")
        command_lists.append("run = CommandList\\EFMIv1\\RegisterMod")
        command_lists.append("$mod_id = $\\EFMIv1\\mod_id")
        command_lists.append("if $mod_id >= 0")
        command_lists.append("    $mod_enabled = 1")
        command_lists.append("endif")
        command_lists.new_line()

        self.merged_translucent_draw_names = []
        self.merged_translucency_mask_textures = {}
        dissolve = getattr(self, "switch_dissolve", None)
        native_drawcalls = {}
        if dissolve is not None:
            for drawcall in getattr(self.blueprint_model, "ordered_draw_obj_data_model_list", ()):
                native_drawcalls.setdefault(drawcall.get_unique_str(), []).append(drawcall)
        for component in active_components:
            component_id = component["component_id"]
            submesh = submesh_by_unique.get(component["unique_str"])
            command_lists.append("[CommandList_Draw_Component" + str(component_id) + "]")
            if use_dhash:
                command_lists.append("run = SnapshotInitialTextures")
            command_lists.append("run = CommandList\\EFMIv1\\OverrideTextures")
            if component["cpu_posed"]:
                cpu_texture_bindings = self._get_merged_profile_texture_binding_list(
                    component
                )
                self._append_texture_binding_lines(
                    command_lists, cpu_texture_bindings, component_id=component_id
                )
                command_lists.append(
                    "; CPU posed/游戏原网格：不绑定导出的 IB/VB，使用游戏原始绘制"
                )
                native_command = "drawindexed = INDEX_COUNT, FIRST_INDEX, 0"
                draws = native_drawcalls.get(component["unique_str"], ())
                if any(dissolve.enabled_for(drawcall) for drawcall in draws):
                    for line in dissolve.native_draw_lines(draws, native_command):
                        command_lists.append(line)
                else:
                    command_lists.append(native_command)
                if use_dhash:
                    command_lists.append("run = RestoreInitialTextures")
                command_lists.new_line()
                continue
            current_key = "indexcount_" + str(component["index_count"])
            diffuse_resource = ""
            if submesh is not None:
                self._append_merged_buffer_bindings(command_lists, submesh)
                self._append_merged_slot_texture_bindings(
                    command_lists,
                    submesh,
                    drawib_drawibmodel_dict.get(submesh.match_draw_ib),
                )
                diffuse_resource = self._get_merged_diffuse_resource_name(
                    submesh,
                    drawib_drawibmodel_dict.get(submesh.match_draw_ib),
                )
                current_key = self._get_submesh_ib_key(submesh)
                if current_key in self.cross_ib_info_dict:
                    _, own_drawcalls = self._split_drawcalls_by_cross_ib(
                        submesh.drawcall_model_list,
                        source_ib_key=current_key,
                    )
                else:
                    own_drawcalls = submesh.drawcall_model_list
                self._append_merged_draw_lines(
                    command_lists, own_drawcalls, diffuse_resource
                )
            else:
                command_lists.append(
                    "; 蓝图中已删除该 GPU 组件：仅提供合并骨骼，不绑定或绘制网格"
                )
            self._append_merged_incoming_cross_ib_draws(
                command_lists,
                current_key,
                diffuse_resource,
            )
            if use_dhash:
                command_lists.append("run = RestoreInitialTextures")
            command_lists.new_line()

        if self.merged_translucent_draw_names:
            # EFMI TTL 每次调用占一层，每帧最多 4 层；切换条件下互斥的绘制不会同时占用。
            print(
                "[EFMI TTL] 半透明绘制 " + str(len(self.merged_translucent_draw_names))
                + " 处: " + ", ".join(self.merged_translucent_draw_names)
            )
            if len(self.merged_translucent_draw_names) > 4:
                print("[EFMI TTL] 警告: 同时绘制的半透明部件超过 4 个时，第 5 个起与第 4 层共用。")

        command_lists.append("[CommandList_Component_DrawInstances]")
        command_lists.append("handling = skip")
        command_lists.append("$\\EFMIv1\\component_count = $component_count")
        command_lists.append("$\\EFMIv1\\bones_count = $bones_count")
        command_lists.append("$\\EFMIv1\\instance_count = $max_instance_count")
        command_lists.append("run = CommandList\\EFMIv1\\Object_ReadConfig")
        command_lists.append("$\\EFMIv1\\lod_level = $lod_level")
        command_lists.append("$\\EFMIv1\\custom_mesh_scale = 1.00")
        command_lists.append("run = CommandList\\EFMIv1\\Component_ReadConfig")
        command_lists.append(
            "Pool\\EFMIv1\\Input_ObjectSpatialIdentity = ref Pool_ObjectSpatialIdentity"
        )
        command_lists.append(
            "run = CommandList\\EFMIv1\\SpatialIdentity_IdentifyComponentInstances"
        )
        command_lists.append(
            "CommandList\\EFMIv1\\Callback_MergedSkeleton_ConnectComponent = "
            "ref CommandList_MergedSkeleton_ConnectComponent"
        )
        command_lists.append("run = CommandList\\EFMIv1\\Component_DrawInstances")
        command_lists.new_line()

        command_lists.append("[CommandList_MergedSkeleton_ConnectComponent]")
        command_lists.append("if !$merged_skeleton_initialized")
        command_lists.append("    $merged_skeleton_initialized = 1")
        command_lists.append("    run = CommandListInitializeMergedSkeleton")
        command_lists.append("endif")
        command_lists.append(
            "Pool\\EFMIv1\\Input_MergedSkeleton_Component_VertexGroupOffsets = "
            "ref Pool_MergedSkeleton_Component_VertexGroupOffsets"
        )
        command_lists.append(
            "Pool\\EFMIv1\\Input_MergedSkeleton_Component_VertexGroupCounts = "
            "ref Pool_MergedSkeleton_Component_VertexGroupCounts"
        )
        command_lists.append(
            "Pool\\EFMIv1\\Input_MergedSkeleton_Component_LodRemaps = "
            "ref Pool_MergedSkeleton_Component_LodRemaps"
        )
        command_lists.append(
            "Pool\\EFMIv1\\Input_MergedSkeleton_Instance_UpdateFrame = "
            "ref Pool_MergedSkeleton_Instance_UpdateFrame"
        )
        command_lists.append(
            "Pool\\EFMIv1\\Input_MergedSkeleton_Instance_LodLevel = "
            "ref Pool_MergedSkeleton_Instance_LodLevel"
        )
        command_lists.append(
            "Resource\\EFMIv1\\Output_MergedSkeleton = ref ResourceMergedSkeletonDataRW"
        )
        command_lists.append("run = CommandList\\EFMIv1\\MergedSkeleton_AttachComponent")
        command_lists.append(
            "vb2->ElementFormat(BLENDINDICES, 0) = R16G16B16A16_UINT"
        )
        command_lists.new_line()

        command_lists.append("[CommandListInitializeMergedSkeleton]")
        command_lists.append(
            "Resource\\EFMIv1\\OutputMergedSkeleton_Template = "
            "ref ResourceMergedSkeletonDataRW"
        )
        command_lists.append("run = CommandList\\EFMIv1\\InitializeMergedSkeleton")
        command_lists.append("local $lod_level_count = $\\EFMIv1\\cfg_ms_max_lod_level_count")
        command_lists.append("local $component_id")
        for component in profile["components"]:
            if component["cpu_posed"]:
                continue
            component_id = component["component_id"]
            command_lists.append("$component_id = " + str(component_id))
            command_lists.append(
                "$Pool_MergedSkeleton_Component_VertexGroupOffsets[$component_id] = "
                + str(component["vg_offset"])
            )
            command_lists.append(
                "$Pool_MergedSkeleton_Component_VertexGroupCounts[$component_id] = "
                + str(component["vg_count"])
            )
            command_lists.append(
                "Pool_MergedSkeleton_Component_LodRemaps"
                "[$component_id*$lod_level_count+0] = null"
            )
            for lod_level in range(1, int(profile.get("max_lod_count", 0)) + 1):
                remap = self.merged_lod_blend_remaps.get(
                    (component_id, lod_level)
                )
                remap_value = (
                    "ref " + remap["resource_name"] if remap else "null"
                )
                command_lists.append(
                    "Pool_MergedSkeleton_Component_LodRemaps"
                    "[$component_id*$lod_level_count+" + str(lod_level) + "] = "
                    + remap_value
                )
        ini_builder.append_section(command_lists)

        entrypoints = M_IniSection(M_SectionType.TextureOverrideIB)
        for component in active_components:
            component_id = component["component_id"]
            submesh = submesh_by_unique.get(component["unique_str"])
            entrypoints.append(
                "[TextureOverride_EntryPoint_Component" + str(component_id) + "]"
            )
            self._append_merged_entrypoint_match(
                entrypoints, component, "Component " + str(component_id) + " LOD0"
            )
            entrypoints.append("$object_detected = 1")
            entrypoints.append("if $mod_enabled && DRAW_TYPE == 4")
            entrypoints.append(
                "    $\\EFMIv1\\component_id = " + str(component_id)
            )
            entrypoints.append(
                "    $\\EFMIv1\\gpu_posed = "
                + ("0" if component["cpu_posed"] else "1")
            )
            if any(
                self._merged_entrypoint_signature(lod)
                != self._merged_entrypoint_signature(component)
                for lod in component.get("lods", [])
            ):
                entrypoints.append("    $lod_level = 0")
            draw_command = self._merged_draw_callback_name(component_id)
            entrypoints.append(
                "    CommandList\\EFMIv1\\Callback_Component_DrawCustom = "
                "ref " + draw_command
            )
            entrypoints.append("    run = CommandList_Component_DrawInstances")
            if submesh is not None and self.blueprint_model.keyname_mkey_dict:
                active_index = draw_ib_active_index_dict.get(submesh.match_draw_ib, 0)
                entrypoints.append("    $active" + str(active_index) + " = 1")
                if GlobalProterties.generate_branch_mod_gui():
                    entrypoints.append("    $ActiveCharacter = 1")
            entrypoints.append("endif")
            entrypoints.new_line()

        for lod_level in range(1, int(profile.get("max_lod_count", 0)) + 1):
            for component in active_components:
                lods = component.get("lods", [])
                if len(lods) < lod_level:
                    continue
                lod = lods[lod_level - 1]
                if (
                    self._merged_entrypoint_signature(lod)
                    == self._merged_entrypoint_signature(component)
                ):
                    continue
                component_id = component["component_id"]
                submesh = submesh_by_unique.get(component["unique_str"])
                entrypoints.append(
                    "[TextureOverride_EntryPoint_Component"
                    + str(component_id) + "_LOD" + str(lod_level) + "]"
                )
                self._append_merged_entrypoint_match(
                    entrypoints, lod,
                    "Component " + str(component_id) + " LOD" + str(lod_level),
                )
                entrypoints.append("$object_detected = 1")
                entrypoints.append("if $mod_enabled && DRAW_TYPE == 4")
                entrypoints.append(
                    "    $\\EFMIv1\\component_id = " + str(component_id)
                )
                entrypoints.append(
                    "    $\\EFMIv1\\gpu_posed = "
                    + ("0" if component["cpu_posed"] else "1")
                )
                entrypoints.append("    $lod_level = " + str(lod_level))
                draw_command = self._merged_draw_callback_name(component_id)
                entrypoints.append(
                    "    CommandList\\EFMIv1\\Callback_Component_DrawCustom = "
                    "ref " + draw_command
                )
                entrypoints.append("    run = CommandList_Component_DrawInstances")
                if submesh is not None and self.blueprint_model.keyname_mkey_dict:
                    active_index = draw_ib_active_index_dict.get(
                        submesh.match_draw_ib, 0
                    )
                    entrypoints.append("    $active" + str(active_index) + " = 1")
                    if GlobalProterties.generate_branch_mod_gui():
                        entrypoints.append("    $ActiveCharacter = 1")
                entrypoints.append("endif")
                entrypoints.new_line()
        ini_builder.append_section(entrypoints)

        resources = M_IniSection(M_SectionType.ResourceBuffer)
        resources.append("[Pool_ObjectSpatialIdentity]")
        resources.append(
            "pool_size = $max_instance_count * $\\EFMIv1\\cfg_spatial_instance_load_ratio"
        )
        resources.append("pool_index_type = spatial")
        resources.append("pool_spatial_radius = $\\EFMIv1\\cfg_spatial_base_radius")
        resources.append(
            "pool_expiration_timeout_frames = $\\EFMIv1\\cfg_spatial_expiration_frames"
        )
        resources.append(
            "pool_expiration_reset_elements = $\\EFMIv1\\cfg_spatial_expiration_reset"
        )
        resources.append(
            "pool_expiration_refresh_on_read = $\\EFMIv1\\cfg_spatial_expiration_read_refresh"
        )
        resources.append(
            "pool_variable_default_value = $\\EFMIv1\\cfg_spatial_detault_value"
        )
        resources.new_line()
        resources.append("[Pool_MergedSkeleton_Component_VertexGroupOffsets]")
        resources.append("pool_size = $component_count")
        resources.append("[Pool_MergedSkeleton_Component_VertexGroupCounts]")
        resources.append("pool_size = $component_count")
        resources.append("[Pool_MergedSkeleton_Component_LodRemaps]")
        resources.append(
            "pool_size = $component_count * $\\EFMIv1\\cfg_ms_max_lod_level_count"
        )
        resources.append("[Pool_MergedSkeleton_Instance_UpdateFrame]")
        resources.append("pool_size = $component_count * $max_instance_count")
        resources.append("[Pool_MergedSkeleton_Instance_LodLevel]")
        resources.append("pool_size = $component_count * $max_instance_count")
        resources.append("[ResourceMergedSkeletonDataRW]")
        resources.append("type = RWBuffer")
        resources.append("format = R32G32B32A32_FLOAT")
        resources.append(
            "array = ($\\EFMIv1\\cfg_ms_implicit_bones_count + "
            "$\\EFMIv1\\cfg_ms_skeletons_count * $bones_count * $max_instance_count) "
            "* $\\EFMIv1\\cfg_ms_bone_entry_size"
        )
        # The merged skeleton buffer is written as a UAV by the skinning
        # compute shader and read as an SRV by the vertex shader. XXMI can
        # infer bind flags through nested ``ref`` chains, but the inference
        # depends on parse order and may drop one of them; a buffer created
        # without the missing usage is never fixed up afterwards, which shows
        # up as correct bone data that the draw cannot read (vs-t0 unbound).
        # Declaring both usages explicitly removes that ordering dependency.
        resources.append("bind_flags = shader_resource unordered_access")
        resources.new_line()
        buffer_folder_name = BlueprintExportHelper.get_current_buffer_folder_name()
        for submesh in self.submesh_model_list:
            prefix = self._merged_resource_prefix(submesh)
            resources.append("[" + prefix + "_Index]")
            resources.append("type = Buffer")
            resources.append("format = DXGI_FORMAT_R32_UINT")
            resources.append(
                "filename = " + buffer_folder_name + "\\"
                + submesh.unique_str + "-Index.buf"
            )
            resources.new_line()
            for category in submesh.category_buffer_dict.keys():
                resources.append("[" + prefix + "_" + category + "]")
                resources.append("type = Buffer")
                resources.append(
                    "stride = "
                    + str(submesh.d3d11_game_type.CategoryStrideDict.get(category, 0))
                )
                resources.append(
                    "filename = " + buffer_folder_name + "\\"
                    + submesh.unique_str + "-" + category + ".buf"
                )
                resources.new_line()
        for variant in self.merged_lod_variant_buffers.values():
            resources.append("[" + variant["resource_name"] + "]")
            resources.append("type = Buffer")
            resources.append("stride = " + str(variant["stride"]))
            resources.append(
                "filename = " + buffer_folder_name + "\\" + variant["filename"]
            )
            resources.new_line()
        for remap in self.merged_lod_blend_remaps.values():
            resources.append("[" + remap["resource_name"] + "]")
            resources.append("type = Buffer")
            resources.append("format = R16_UINT")
            resources.append(
                "filename = " + buffer_folder_name + "\\" + remap["filename"]
            )
            resources.new_line()
        for fallback in getattr(self, "efmi_physics_fallback_buffers", {}).values():
            resources.append("[" + fallback["resource_name"] + "]")
            resources.append("type = Buffer")
            resources.append("stride = " + str(fallback["stride"]))
            resources.append("filename = " + buffer_folder_name + "\\" + fallback["filename"])
            resources.new_line()
        ini_builder.append_section(resources)

        if not GlobalProterties.forbid_auto_texture_ini():
            texture_resources = M_IniSection(M_SectionType.ResourceTexture)
            appended_names = set()
            for drawib_model in self.drawib_model_list:
                for submesh in drawib_model.submesh_model_list:
                    for texture_info in self._get_merged_texture_binding_list(
                        submesh, drawib_model
                    ):
                        if getattr(texture_info, "mark_type", "") != "Slot":
                            continue
                        resource_name = texture_info.get_resource_name()
                        if resource_name in appended_names:
                            continue
                        appended_names.add(resource_name)
                        texture_resources.append("[" + resource_name + "]")
                        texture_resources.append(
                            "filename = Textures/" + texture_info.mark_filename
                        )
                        texture_resources.new_line()
            for bindings in self.merged_auto_texture_binding_dict.values():
                for texture_info in bindings:
                    resource_name = texture_info.get_resource_name()
                    if resource_name in appended_names:
                        continue
                    appended_names.add(resource_name)
                    texture_resources.append("[" + resource_name + "]")
                    texture_resources.append(
                        "filename = Textures/" + texture_info.mark_filename
                    )
                    texture_resources.new_line()
            ini_builder.append_section(texture_resources)
        self._append_dhash_texture_filters(ini_builder)
        self._append_merged_translucency_mask_resources(ini_builder)

        mod_info = M_IniSection(M_SectionType.ResourceModInfo)
        mod_info.append("[ResourceModName]")
        mod_info.append('type = Buffer')
        mod_info.append('data = "' + workspace_name + '"')
        mod_info.append("[ResourceModAuthor]")
        mod_info.append("[ResourceModDesc]")
        mod_info.append("[ResourceModLink]")
        mod_info.append("[ResourceModLogo]")
        ini_builder.append_section(mod_info)

        for drawib_model in self.drawib_model_list:
            M_IniHelper.move_slot_style_textures(draw_ib_model=drawib_model)
        self._copy_merged_auto_texture_files()
        self._copy_merged_translucency_mask_textures()
        GlobalKeyCountHelper.generated_mod_number = len(self.drawib_model_list)
        M_IniHelper.add_branch_key_sections(
            ini_builder=ini_builder,
            key_name_mkey_dict=self.blueprint_model.keyname_mkey_dict,
        )
        M_IniHelperGUI.add_branch_mod_gui_section(
            ini_builder=ini_builder,
            key_name_mkey_dict=self.blueprint_model.keyname_mkey_dict,
        )

        ini_filepath = os.path.join(
            GlobalConfig.path_generate_mod_folder(),
            GlobalConfig.get_workspace_name() + ".ini",
        )
        runtime_files = self._append_dissolve_runtime(ini_builder)
        runtime = getattr(self, "efmi_physics_runtime", None)
        if runtime:
            # Append generated sections to the builder so its content hash also
            # covers the optional runtime.  Commit the INI last, atomically.
            physics_constants, physics_present, physics_lines = split_runtime_sections(
                runtime.ini_text,
            )
            for line in physics_constants:
                constants.append(line)
            for line in physics_present:
                present.append(line)
            physics_section = M_IniSection(M_SectionType.CommandList)
            for line in physics_lines:
                physics_section.append(line)
            ini_builder.append_section(physics_section)
            runtime_files.update(runtime.files)
        if runtime_files:
            with atomic_ini_target(ini_filepath) as temporary_ini:
                ini_builder.save_to_file(temporary_ini)
                write_runtime_files(
                    GlobalConfig.path_generate_mod_folder(), runtime_files,
                )
        else:
            ini_builder.save_to_file(ini_filepath)

    def generate_ini_file(self):
        self.dhash_texture_filters = {}
        dissolve = getattr(self, "switch_dissolve", None)
        if dissolve is not None:
            dissolve.reset_commands()
        if self.merged_skeleton_mode:
            return self._generate_merged_skeleton_ini_file()

        ini_builder = M_IniBuilder()
        drawib_drawibmodel_dict = {
            drawib_model.draw_ib: drawib_model
            for drawib_model in self.drawib_model_list
        }
        draw_ib_active_index_dict = {
            drawib_model.draw_ib: index
            for index, drawib_model in enumerate(self.drawib_model_list)
        }

        if self.has_cross_ib:
            for node_name, cross_ib_method in self.cross_ib_method_dict.items():
                if cross_ib_method != 'END_FIELD':
                    print(f"[CrossIB] 警告: 节点 {node_name} 使用的跨 IB 方式 '{cross_ib_method}' 不适用于 EFMI 模式")
                    self.has_cross_ib = False
                    break

        if self.has_cross_ib:
            self._add_cross_ib_present_section(ini_builder)
            self._add_cross_ib_resource_id_sections(ini_builder)

        M_IniHelper.generate_hash_style_texture_ini(
            ini_builder=ini_builder,
            drawib_drawibmodel_dict=drawib_drawibmodel_dict,
        )

        self._integrate_object_swap_ini_hook(ini_builder)

        texture_override_ib_section = M_IniSection(M_SectionType.TextureOverrideIB)
        use_dhash = GlobalProterties.use_dhash_texture() and not GlobalProterties.forbid_auto_texture_ini()

        for component_id, submesh_model in enumerate(self.submesh_model_list):
            drawib_model = drawib_drawibmodel_dict.get(submesh_model.match_draw_ib)
            active_index = draw_ib_active_index_dict.get(submesh_model.match_draw_ib, 0)

            current_ib_key = self._get_submesh_ib_key(submesh_model)

            is_source_ib = current_ib_key in self.cross_ib_info_dict
            source_ib_list_for_target = self.cross_ib_target_info.get(current_ib_key, [])
            is_target_ib = len(source_ib_list_for_target) > 0

            if self.cross_ib_match_mode == 'INDEX_COUNT':
                current_identifier = submesh_model.match_index_count
            else:
                current_identifier = submesh_model.match_draw_ib

            texture_override_ib_section.append("[TextureOverride_" + submesh_model.unique_str.replace("-","_") + "]")
            texture_override_ib_section.append("hash = " + submesh_model.match_draw_ib)
            texture_override_ib_section.append("match_first_index = " + submesh_model.match_first_index)
            texture_override_ib_section.append("match_index_count = " + submesh_model.match_index_count)
            texture_override_ib_section.append("handling = skip")

            if is_target_ib:
                texture_override_ib_section.append("analyse_options = deferred_ctx_immediate dump_rt dump_cb dump_vb dump_ib buf txt dds dump_tex dds symlink")

            if use_dhash:
                texture_override_ib_section.append("run = SnapshotInitialTextures")
            texture_override_ib_section.append("run = CommandList\\EFMIv1\\OverrideTextures")

            ib_resource_name = "Resource_" + submesh_model.unique_str.replace("-","_") + "_Index"
            texture_override_ib_section.append("ib = " + ib_resource_name)

            for category in submesh_model.category_buffer_dict.keys():
                category_slot = submesh_model.d3d11_game_type.CategoryExtractSlotDict.get(category,"unknown_slot")
                category_resource_name = "Resource_" + submesh_model.unique_str.replace("-","_")  + "_" + category
                texture_override_ib_section.append(category_slot + " = " + category_resource_name)

            unique_str = submesh_model.unique_str
            texture_override_ib_section.append("vb3 = Resource_" + unique_str.replace('-', '_') + "_Position")

            if not GlobalProterties.forbid_auto_texture_ini() and drawib_model is not None:
                texture_markup_info_list = drawib_model.get_submesh_texture_markup_info_list(submesh_model)
                self._append_texture_binding_lines(
                    texture_override_ib_section, texture_markup_info_list, component_id=component_id
                )

            is_both_source_and_target = is_source_ib and is_target_ib and self.has_cross_ib

            if is_both_source_and_target:
                cross_ib_drawcalls, non_cross_ib_drawcalls = self._split_drawcalls_by_cross_ib(
                    submesh_model.drawcall_model_list,
                    source_ib_key=current_ib_key
                )

                target_ib_keys = self.cross_ib_source_to_target_dict.get(current_ib_key, [])
                grouped_source_drawcalls = self._group_drawcalls_by_cross_ib_target(
                    cross_ib_drawcalls, current_ib_key, target_ib_keys
                )

                for (target_ib_key, vb_condition), objects in grouped_source_drawcalls.items():
                    if not objects:
                        continue

                    texture_override_ib_section.append(";跨 iB 区域")
                    source_branch_lines = []
                    self._append_cross_ib_source_branches(
                        source_branch_lines, vb_condition, current_identifier,
                        self._get_instanced_draw_lines(objects),
                    )
                    for source_branch_line in source_branch_lines:
                        texture_override_ib_section.append(source_branch_line)

                texture_override_ib_section.append(";不需要跨 Ib 的物体引用")

                if non_cross_ib_drawcalls:
                    drawindexed_str_list = self._get_instanced_draw_lines(non_cross_ib_drawcalls)
                    for drawindexed_str in drawindexed_str_list:
                        if drawindexed_str.strip():
                            texture_override_ib_section.append(drawindexed_str)

                if is_target_ib and source_ib_list_for_target:
                    self._append_target_cross_ib_blocks(
                        texture_override_ib_section, source_ib_list_for_target, current_ib_key
                    )

                texture_override_ib_section.append("")
                texture_override_ib_section.append("post vs-cb1 = null")
                texture_override_ib_section.append("post vs-cb2 = null")
                texture_override_ib_section.append("post vs-t0 = null")
                texture_override_ib_section.append("post cs-t2 = null")

            elif is_source_ib and self.has_cross_ib:
                target_ib_keys = self.cross_ib_source_to_target_dict.get(current_ib_key, [])
                target_ib_key = target_ib_keys[0] if target_ib_keys else None
                cross_ib_lines = self._generate_cross_ib_block_for_source(
                    current_identifier, submesh_model.drawcall_model_list,
                    source_ib_key=current_ib_key, target_ib_key=target_ib_key
                )
                for line in cross_ib_lines:
                    texture_override_ib_section.append(line)

            elif is_target_ib and self.has_cross_ib and source_ib_list_for_target:
                all_target_drawcalls = submesh_model.drawcall_model_list
                if all_target_drawcalls:
                    drawindexed_str_list = self._get_instanced_draw_lines(all_target_drawcalls)
                    for drawindexed_str in drawindexed_str_list:
                        if drawindexed_str.strip():
                            texture_override_ib_section.append(drawindexed_str)

                self._append_target_cross_ib_blocks(
                    texture_override_ib_section, source_ib_list_for_target, current_ib_key
                )

                texture_override_ib_section.append("")
                texture_override_ib_section.append("post vs-cb1 = null")
                texture_override_ib_section.append("post vs-cb2 = null")
                texture_override_ib_section.append("post vs-t0 = null")
                texture_override_ib_section.append("post cs-t2 = null")

            else:
                for draw_line in self._get_instanced_draw_lines(submesh_model.drawcall_model_list):
                    texture_override_ib_section.append(draw_line)

            if len(self.blueprint_model.keyname_mkey_dict.keys()) != 0:
                texture_override_ib_section.append("$active" + str(active_index) + " = 1")
                if GlobalProterties.generate_branch_mod_gui():
                    texture_override_ib_section.append("$ActiveCharacter = 1")

            if use_dhash:
                texture_override_ib_section.append("run = RestoreInitialTextures")
            texture_override_ib_section.new_line()

        ini_builder.append_section(texture_override_ib_section)
        self._append_dhash_texture_filters(ini_builder)

        resource_buffer_section = M_IniSection(M_SectionType.ResourceBuffer)
        buffer_folder_name = BlueprintExportHelper.get_current_buffer_folder_name()
        for submesh_model in self.submesh_model_list:
            ib_resource_name = "Resource_" + submesh_model.unique_str.replace("-","_") + "_Index"
            resource_buffer_section.append("[" + ib_resource_name + "]")
            resource_buffer_section.append("type = Buffer")
            resource_buffer_section.append("format = DXGI_FORMAT_R32_UINT")
            resource_buffer_section.append("filename = " + buffer_folder_name + "\\" + submesh_model.unique_str + "-Index.buf")
            resource_buffer_section.new_line()

            for category in submesh_model.category_buffer_dict.keys():
                category_resource_name = "Resource_" + submesh_model.unique_str.replace("-","_")  + "_" + category
                stride = submesh_model.d3d11_game_type.CategoryStrideDict.get(category,0)
                resource_buffer_section.append("[" + category_resource_name + "]")
                resource_buffer_section.append("type = Buffer")
                resource_buffer_section.append("stride = " + str(stride))
                resource_buffer_section.append("filename = " + buffer_folder_name + "\\" + submesh_model.unique_str + "-" + category + ".buf")
                resource_buffer_section.new_line()

        if not GlobalProterties.forbid_auto_texture_ini():
            resource_texture_section = M_IniSection(M_SectionType.ResourceTexture)
            appended_resource_names = set()
            for drawib_model in self.drawib_model_list:
                for submesh_model in drawib_model.submesh_model_list:
                    for texture_markup_info in drawib_model.get_submesh_texture_markup_info_list(submesh_model):
                        if getattr(texture_markup_info, "mark_type", "") != "Slot":
                            continue
                        resource_name = texture_markup_info.get_resource_name()
                        if resource_name in appended_resource_names:
                            continue
                        appended_resource_names.add(resource_name)
                        resource_texture_section.append("[" + texture_markup_info.get_resource_name() + "]")
                        resource_texture_section.append("filename = Textures/" + texture_markup_info.mark_filename)
                        resource_texture_section.new_line()
            ini_builder.append_section(resource_texture_section)

        ini_builder.append_section(resource_buffer_section)

        for drawib_model in self.drawib_model_list:
            M_IniHelper.move_slot_style_textures(draw_ib_model=drawib_model)

        GlobalKeyCountHelper.generated_mod_number = len(self.drawib_model_list)
        M_IniHelper.add_branch_key_sections(
            ini_builder=ini_builder,
            key_name_mkey_dict=self.blueprint_model.keyname_mkey_dict,
        )
        M_IniHelperGUI.add_branch_mod_gui_section(
            ini_builder=ini_builder,
            key_name_mkey_dict=self.blueprint_model.keyname_mkey_dict,
        )

        ini_filepath = os.path.join(GlobalConfig.path_generate_mod_folder(), GlobalConfig.get_workspace_name() + ".ini")
        runtime_files = self._append_dissolve_runtime(ini_builder)
        if runtime_files:
            with atomic_ini_target(ini_filepath) as temporary_ini:
                ini_builder.save_to_file(temporary_ini)
                write_runtime_files(GlobalConfig.path_generate_mod_folder(), runtime_files)
        else:
            ini_builder.save_to_file(ini_filepath)

        if self.has_cross_ib:
            self._copy_cross_ib_hlsl_files()

    def _append_target_cross_ib_blocks(self, section, source_ib_list_for_target, current_ib_key):
        for source_ib_key in source_ib_list_for_target:
            if self.cross_ib_match_mode == 'INDEX_COUNT':
                source_identifier = source_ib_key.replace('indexcount_', '') if source_ib_key.startswith('indexcount_') else source_ib_key.split("_")[0]
            else:
                source_hash = source_ib_key.split("_")[0]
                source_identifier = source_hash

            source_submesh = self._find_source_submesh_by_ib_key(source_ib_key)
            source_drawib_model = self._find_source_drawib_by_ib_key(source_ib_key)

            if not source_submesh or not source_drawib_model:
                continue

            cross_drawcalls, _ = self._split_drawcalls_by_cross_ib(
                source_submesh.drawcall_model_list,
                source_ib_key=source_ib_key,
                target_ib_key=current_ib_key
            )

            if not cross_drawcalls:
                continue

            grouped_cross_drawcalls = {}
            for drawcall_model in cross_drawcalls:
                obj_name = drawcall_model.obj_name if hasattr(drawcall_model, 'obj_name') else str(drawcall_model)
                vb_condition_target = self._get_vb_condition_for_object(obj_name, source_ib_key, current_ib_key, 'target')
                if vb_condition_target not in grouped_cross_drawcalls:
                    grouped_cross_drawcalls[vb_condition_target] = []
                grouped_cross_drawcalls[vb_condition_target].append(drawcall_model)

            for vb_condition_target, objects in grouped_cross_drawcalls.items():
                if not objects:
                    continue

                section.append(f";跨 IB 身份块,绘制 {source_identifier} 需要跨 Ib 的物体引用")
                if vb_condition_target:
                    section.append(vb_condition_target)
                section.append(f"    cs-t2 = ResourceID_{source_identifier}")
                section.append(f"    run = CustomShader_RedirectCB1_{source_identifier}")
                section.append(f"    vs-t0 = ResourceFakeT0_SRV_{source_identifier}")
                # 202/203 回放通道通过 vs-cb2 重放记录的本体数据 (fix-efmi-cross-ib skill)
                section.append(f"    vs-cb2 = ResourceFakeCB1_{source_identifier}")
                section.append("    ;跨 IB 块数据区域")

                source_unique_str = source_submesh.unique_str
                section.append(f"    vb0 = Resource_{source_unique_str.replace('-', '_')}_Position")
                section.append(f"    vb1 = Resource_{source_unique_str.replace('-', '_')}_Texcoord")
                section.append(f"    vb2 = Resource_{source_unique_str.replace('-', '_')}_Blend")
                section.append(f"    vb3 = Resource_{source_unique_str.replace('-', '_')}_Position")
                src_ib_resource_name = "Resource_" + source_unique_str.replace('-', '_') + "_Index"
                section.append(f"    ib = {src_ib_resource_name}")

                section.append(";所有需要跨 Ib 的物体引用")

                drawindexed_str_list = self._get_instanced_draw_lines(objects)
                for drawindexed_str in drawindexed_str_list:
                    if drawindexed_str.strip():
                        section.append(drawindexed_str)

                # 条件为空 (目标槽位全部未勾选) 时上方没有输出 if，不能输出孤立的 endif
                if vb_condition_target:
                    section.append("endif")

    def _copy_cross_ib_hlsl_files(self):
        addon_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
        source_dir = os.path.join(addon_dir, "Toolset", "old")

        if not os.path.exists(source_dir):
            print(f"[CrossIB] 警告: Toolset目录不存在: {source_dir}")
            return

        hlsl_files = [
            'extract_cb1_ps.hlsl',
            'extract_cb1_vs.hlsl',
            'extract_capture_cb1_vs.hlsl',
            'record_bones_cs.hlsl',
            'redirect_cb1_cs.hlsl'
        ]

        mod_export_path = GlobalConfig.path_generate_mod_folder()
        res_dir = os.path.join(mod_export_path, "res")
        os.makedirs(res_dir, exist_ok=True)

        copied_count = 0
        for hlsl_file in hlsl_files:
            source_file = os.path.join(source_dir, hlsl_file)
            target_file = os.path.join(res_dir, hlsl_file)

            if os.path.exists(source_file):
                # 框架 HLSL 必须与生成的 ini 结构保持一致，始终覆盖旧副本
                # (否则修复 shader 后重新生成 Mod 仍会残留过期版本，如旧的 b1 版 extract_cb1_vs)
                shutil.copy2(source_file, target_file)
                print(f"[CrossIB] 已复制: {hlsl_file}")
                copied_count += 1
            else:
                print(f"[CrossIB] 警告: 源文件不存在: {source_file}")

        print(f"[CrossIB] 共复制 {copied_count} 个HLSL文件到 {res_dir}")

    def _integrate_object_swap_ini_hook(self, ini_builder: M_IniBuilder):
        try:
            from ...blueprint.node_swap_ini import SwapKeyINIIntegrator
            from ...blueprint.export_helper import BlueprintExportHelper

            blueprint_tree = BlueprintExportHelper.get_current_blueprint_tree()
            if not blueprint_tree:
                return

            registry = getattr(self.blueprint_model, '_swap_key_registry', None)

            SwapKeyINIIntegrator.integrate_to_export(ini_builder, blueprint_tree, registry=registry)

        except ImportError:
            pass
        except Exception as e:
            from ...utils.log_utils import LOG
            LOG.warning(f"⚠️ 物体切换节点 INI 集成钩子执行失败: {e}")

    def _append_dissolve_runtime(self, ini_builder):
        dissolve = getattr(self, "switch_dissolve", None)
        return dissolve.append_sections(ini_builder) if dissolve is not None else {}

    def export(self):
        TimerUtils.start_stage("缓冲文件生成")
        self.generate_buffer_files()
        TimerUtils.end_stage("缓冲文件生成")

        TimerUtils.start_stage("INI配置生成")
        self.generate_ini_file()
        TimerUtils.end_stage("INI配置生成")

    def export_buffers_only(self):
        """只导出 Buffer 文件，不生成 INI 配置"""
        TimerUtils.start_stage("缓冲文件生成")
        self.generate_buffer_files()
        TimerUtils.end_stage("缓冲文件生成")
