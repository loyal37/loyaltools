import re

from .m_ini_builder import M_IniSection, M_SectionType
from ..efmi_extract.migoto_io.migoto_model.types import DXGI_FORMAT


_TEXTURE_ROLES = {"DiffuseMap": "Diffuse", "LightMap": "Light", "NormalMap": "Normal"}


def source_fingerprint(texture):
    dhash = str(getattr(texture, "source_dhash", "") or "").strip().lower()
    format_name = str(getattr(texture, "source_format", "") or "").strip().upper().removeprefix("DXGI_FORMAT_")
    if (re.fullmatch(r"[0-9a-f]{16}", dhash) and format_name != "UNKNOWN"
            and "DXGI_FORMAT_" + format_name in DXGI_FORMAT.__members__):
        return format_name, dhash
    return None


def iter_dhash_bindings(filters, textures, component_id):
    """Register original texture filters and yield the texture and filter for each slot mark."""
    for texture in textures:
        if getattr(texture, "mark_type", "") != "Slot":
            continue
        if component_id is None:
            raise ValueError("dHash 贴图缺少组件编号。")
        fingerprint = source_fingerprint(texture)
        if fingerprint is None:
            raise ValueError(
                f"Component{component_id} 的贴图 {texture.mark_filename}"
                " 缺少有效的原图 dHash/格式。请使用带 dHash 的抓帧重新提取并标记贴图，或关闭 dHash纹理。"
            )
        role = _TEXTURE_ROLES.get(texture.mark_name, texture.mark_name)
        if not re.fullmatch(r"[A-Za-z0-9_]+", role):
            raise ValueError("dHash 贴图标记名称无效: " + str(role))
        name = f"Filter_Component{component_id}_{role}"
        key = name.lower()
        previous = filters.get(key)
        if previous is not None:
            if previous[1:] != fingerprint:
                raise ValueError(name + " 对应多张不同原图，请使用不同的贴图标记名称。")
            name = previous[0]
        else:
            filters[key] = (name, *fingerprint)
        yield texture, name


def append_dhash_bindings(section, filters, textures, component_id, indent=""):
    for texture, name in iter_dhash_bindings(filters, textures, component_id):
        section.append(f"{indent}ps-t[{name}] = ref {texture.get_resource_name()}")


def append_dhash_filters(builder, filters):
    section = M_IniSection(M_SectionType.ResourceTexture)
    for name, format_name, dhash in filters.values():
        section.append(f"[{name}]")
        section.append(f"match_format = {format_name}")
        section.append(f"match_dhash = {dhash}")
        section.new_line()
    builder.append_section(section)
