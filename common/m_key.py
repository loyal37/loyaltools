import math


DEFAULT_DISSOLVE_DURATION = 0.1
MIN_DISSOLVE_DURATION = 0.1
MAX_DISSOLVE_DURATION = 5.0


def normalize_dissolve_duration(value=DEFAULT_DISSOLVE_DURATION):
    """Resolve legacy/malformed metadata and keep dissolve seconds in range."""
    try:
        duration = float(value)
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_DISSOLVE_DURATION
    if not math.isfinite(duration):
        return DEFAULT_DISSOLVE_DURATION
    # RNA floats are single precision; remove storage noise before fingerprints
    # and INI emission while retaining sub-millisecond input precision.
    return round(min(MAX_DISSOLVE_DURATION, max(MIN_DISSOLVE_DURATION, duration)), 6)


class M_Key:
    """按键配置类
    
    用于存储按键相关的配置信息，包括按键名称、值、备注等。
    在蓝图模型解析过程中生成，用于最终生成 INI 配置。
    
    Attributes:
        key_name: 声明的 key 名称，一般按照声明顺序为 $swapkey + 数字
        key_value: 具体的按键 VK 值
        value_list: 值列表，用于循环切换
        initialize_value: 初始值
        initialize_vk_str: 虚拟按键组合，遵循 3Dmigoto 的解析格式
        tmp_value: 用于 chain_key_list 中传递使用的临时值
        comment: 备注信息，会以注释形式生成到配置表中
        condition_operator: 该条件与前面条件之间的逻辑运算符（&& 或 ||）
        enable_dissolve: 是否为当前物体切换条件启用 EFMI 烧蚀效果
        dissolve_duration: 当前物体切换条件的烧蚀时长（秒）
    """

    def __init__(self):
        """初始化 M_Key 实例"""
        self.key_name = ""  # 声明的 key 名称，格式为 $swapkeyN
        self.key_value = ""  # 具体的按键 VK 值
        self.value_list:list[int] = []  # 值列表，用于循环切换
        
        self.initialize_value = 0  # 初始值
        self.initialize_vk_str = ""  # 虚拟按键组合，遵循 3Dmigoto 的解析格式

        self.tmp_value = 0  # 用于 chain_key_list 中传递使用的临时值
        
        self.comment = ""  # 备注信息，会以注释形式生成到配置表中
        
        self.condition_operator = "&&"  # 该条件与前面条件之间的逻辑运算符（第一个条件忽略此值）
        self.is_swapkey = False  # 标记是否为物体切换节点的变量（由 node_swap_ini.py 单独处理）
        self.enable_dissolve = False  # 仅当前物体切换条件可显式启用烧蚀
        self.dissolve_duration = DEFAULT_DISSOLVE_DURATION

    def __str__(self) -> str:
        """返回 M_Key 的字符串表示
        
        Returns:
            str: 包含所有属性的字符串表示
        """
        return (f"M_Key(key_name='{self.key_name}', key_value='{self.key_value}', "
                f"value_list={self.value_list}, initialize_value={self.initialize_value}, "
                f"tmp_value={self.tmp_value}, comment='{self.comment}', "
                f"condition_operator='{self.condition_operator}')")
